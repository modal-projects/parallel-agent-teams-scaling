"""A team (team.run_team): k agents on one task sharing a channel, without sandboxes.

Covers:
  1. a forum team end to end, over fake sandboxes (team_fakes.py) against the real channel service:
     every member's wiring (env, tool mount, prompt, restart knobs), the rows (member/team_size/channel,
     trial ids `{base}__agent_{i}`), the durable launch record + member results, the channel mirror,
     and the summary (the team's score is its best member's);
  2. the gates: a backend without resume, a team of one, an unknown channel;
  3. the `team:` YAML block (size, channel, spawn_stagger_s, variant kept);
  4. the close-out helpers: spawn stagger, the bounded wait on member threads, the crossing fill from
     the durable volume.
"""

from __future__ import annotations

import json
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from team_fakes import FakeBackend, fake_members

from agentteams import team
from agentteams.agents.cli_agent import CliAgent
from agentteams.agents.prompt import compose_forum_instruction, resume_instruction
from agentteams.channels import FORUM_TOOL
from agentteams.experiment import TeamConfig, load_experiment
from agentteams.stores import layout
from agentteams.stores.local import LocalRunStore
from agentteams.task import load_task

ROOT = Path(__file__).resolve().parents[1]
KDA = ROOT / "tasks/kernelbench/kda-chunk-forward"
AGENT = CliAgent(cli="claude", model="Qwen/Qwen3.8-27B", base_url="https://model.example", websearch=False)


def _yaml(tmp_path: Path, body: str):
    p = tmp_path / "spec.yaml"
    p.write_text(body)
    return load_experiment(p, tasks_dir=ROOT / "tasks")


# --------------------------------------------------------------------------- 1. a forum team

def test_forum_team_end_to_end(channel_service, tmp_path):
    task = load_task(KDA)
    store = LocalRunStore(tmp_path / "run", run_id="g/run")
    trials, said = [], []
    with fake_members({}) as (calls, launches):
        summary = team.run_team(task, AGENT, FakeBackend(channel_service), run_store=store, size=3,
                                channel="forum", agent_timeout_s=60, on_trial=trials.append,
                                on_event=said.append)
    base = layout.trial_id(task.id, AGENT.name)
    ids = ["agent_0", "agent_1", "agent_2"]
    assert launches == {"agent": 3, "verifier": 3}, "every member has its own agent sandbox and verifier"

    # wiring: one salted namespace for the team, each member's own id, the forum tool, its own judge
    bus = {c["env"]["BUS_URL"] for c in calls.values()}
    assert len(bus) == 1
    (bus_url,) = bus
    assert bus_url.startswith(f"{channel_service}/g_run__{base}__") and len(bus_url) > len(channel_service) + 40
    for me in ids:
        c = calls[me]
        assert c["env"] == {"JUDGE_URL": "http://judge:8082", "AGENT_ID": me, "BUS_URL": bus_url}, c["env"]
        assert c["mounts"] == [FORUM_TOOL]
        assert c["instruction"] == compose_forum_instruction(task.instruction, n_peers=3, metric="score")
        assert c["instruction"].startswith(task.instruction.rstrip()) and "/app/comm.py" in c["instruction"]
        assert c["resume_prompt"] == resume_instruction()
        assert c["reseed_note"] is None, "a forum member re-seeds with the parallel agent's note"
        assert c["max_turns"] == team.MAX_TURNS == 600
        assert c["preempt_restart"] is True and c["progress_probe"], "members restart and run the stall watchdog"
        assert c["stop_requested"] == store.stop_requested, "the harness STOP flag reaches every member"

    # rows: one per member, in member order
    assert [t.id for t in trials] == [f"{base}__{me}" for me in ids]
    for t, me in zip(trials, ids):
        assert t.agent == {**AGENT.spec(), "member": me, "team_size": 3, "channel": "forum"}
        assert "role" not in t.agent, "role is an orchestrator-channel field"
        assert (t.status, t.reward, t.score, t.task_id) == ("success", 0.5, 40.0 + ids.index(me), task.id)
        assert t.backend == "modal" and t.score_direction == "max" and t.usage == {"cost_usd": 1.5}

    # durable records: the launch record, then one member_result.json per member
    launch = json.loads(store.read_text(f"bus/{base}/{layout.TEAM_LAUNCH_FILE}"))
    assert launch["members"] == ids and launch["bus_url"] == bus_url
    for me in ids:
        rec = json.loads(store.read_text(f"{base}__{me}/{layout.MEMBER_RESULT_FILE}"))
        assert rec["status"] == "success" and rec["grade"][:2] == [0.5, 40.0 + ids.index(me)]
        assert rec["agent"]["member"] == me and rec["task_id"] == task.id

    # the final mirror: every post, bodies included
    posts = [json.loads(x) for x in store.read_text(f"bus/{base}/forum/posts.jsonl").splitlines()]
    assert sorted(p["author"] for p in posts) == ids and all(p["body"] == "what I found" for p in posts)
    assert "forum: mirrored 3 post(s) to the run store (final)" in said

    # the summary: the team's score is its best member's
    assert summary == {
        "task_id": task.id, "team": base, "agent": AGENT.spec(), "team_size": 3, "channel": "forum",
        "channel_url": bus_url, "orchestrator": None, "best_reward": 0.5, "best_score": 42.0,
        "best_member": f"{base}__agent_2", "total_cost_usd": 4.5}


def test_replicas_and_recorded_task_id_name_the_team(channel_service, tmp_path):
    task = load_task(KDA)
    store = LocalRunStore(tmp_path / "run")
    trials = []
    with fake_members({}):
        summary = team.run_team(task, AGENT, FakeBackend(channel_service), run_store=store, size=2,
                                channel="forum", agent_timeout_s=60, record_task_id=f"{task.id}-forum2",
                                replica=3, on_trial=trials.append)
    base = layout.trial_id(f"{task.id}-forum2", AGENT.name, "rep3")
    assert summary["team"] == base and summary["task_id"] == f"{task.id}-forum2"
    assert [t.id for t in trials] == [f"{base}__agent_0", f"{base}__agent_1"]
    assert {t.task_id for t in trials} == {f"{task.id}-forum2"}


def test_a_member_crash_is_recorded_and_never_sinks_the_team(channel_service, tmp_path):
    task = load_task(KDA)
    trials, said = [], []
    with fake_members({}) as (calls, launches):
        fake = team.run_agent_phase

        def crash_agent_1(task, agent, backend, **kw):
            if kw["extra_env"]["AGENT_ID"] == "agent_1":
                raise RuntimeError("sandbox create failed")
            return fake(task, agent, backend, **kw)

        team.run_agent_phase = crash_agent_1
        summary = team.run_team(task, AGENT, FakeBackend(channel_service), run_dir=tmp_path / "run", size=3,
                                channel="forum", agent_timeout_s=60, on_trial=trials.append, on_event=said.append)
    by = {t.agent["member"]: t for t in trials}
    assert by["agent_1"].status == "error" and by["agent_1"].usage == {"error": "sandbox create failed"}
    assert by["agent_1"].score is None
    assert by["agent_0"].status == by["agent_2"].status == "success"
    assert any("agent_1: agent phase crashed, recording as error" in m for m in said)
    assert summary["best_score"] == 42.0


# --------------------------------------------------------------------------- 2. gates

@pytest.mark.parametrize("kw,backend,why", [
    ({"size": 2, "channel": "forum"}, types.SimpleNamespace(supports_resume=False), "keeps a sandbox alive"),
    ({"size": 1, "channel": "forum"}, FakeBackend("http://unused"), "at least 2 agents"),
    ({"size": 3, "channel": "chat"}, FakeBackend("http://unused"), "team channel must be one of"),
])
def test_run_team_gates(tmp_path, kw, backend, why):
    with pytest.raises(SystemExit, match=why):
        team.run_team(load_task(KDA), AGENT, backend, run_dir=tmp_path / "run", agent_timeout_s=60,
                      on_trial=lambda _t: None, **kw)


def test_run_team_needs_a_store():
    with pytest.raises(ValueError, match="run_store or run_dir"):
        team.run_team(load_task(KDA), AGENT, FakeBackend("http://unused"), size=2, channel="forum",
                      agent_timeout_s=60, on_trial=lambda _t: None)


# --------------------------------------------------------------------------- 3. the team: block

def test_team_config_parses(tmp_path):
    exp = _yaml(tmp_path, """
name: forum_test
tasks: [kernelbench/kda-chunk-forward]
variant: forum4
agent: {cli: codex, model: gpt-5.5, websearch: true, judge_during_trial: false}
agent_timeout_s: 72000
backend: modal
team: {size: 4, channel: forum}
""")
    assert exp.team == TeamConfig(size=4, channel="forum")
    assert exp.specs and exp.specs[0].task_variant == "forum4", "variant is honored with a team, not rejected"
    assert exp.specs[0].agent_timeout_s == 72000 and not exp.specs[0].agent.uses_judge
    assert _yaml(tmp_path, "name: x\ntasks: [kernelbench/kda-chunk-forward]\nagent: {cli: codex}\n").team is None


def _team_block(tmp_path, block: str):
    return _yaml(tmp_path, f"name: x\ntasks: [kernelbench/kda-chunk-forward]\nagent: {{cli: codex}}\nteam: {block}\n").team


def test_spawn_stagger_default_parse_and_range(tmp_path):
    assert _team_block(tmp_path, "{size: 4, channel: forum}").spawn_stagger_s == 0.0, "default: all at once"
    assert _team_block(tmp_path, "{size: 4, channel: forum, spawn_stagger_s: 6}").spawn_stagger_s == 6.0
    for bad in (61, -1):
        with pytest.raises(ValueError, match="0..60"):
            _team_block(tmp_path, f"{{size: 4, channel: forum, spawn_stagger_s: {bad}}}")


@pytest.mark.parametrize("block,why", [
    ("{size: 1, channel: forum}", "size must be >= 2"),
    ("{size: 4, channel: chat}", "team.channel must be one of"),
    ("{size: 4, channel: forum, agents: 4}", "unknown key"),
])
def test_team_block_rejects(tmp_path, block, why):
    with pytest.raises(ValueError, match=why):
        _team_block(tmp_path, block)


# --------------------------------------------------------------------------- 4. close-out helpers

def test_staggered_submit_sleeps_between_members_not_before_the_first():
    sleeps: list[float] = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = team._staggered_submit(ex, lambda i: i * 10, 5, 6.0, sleep=sleeps.append)
        assert [f.result() for f in futs] == [0, 10, 20, 30, 40], "every member runs, in order"
    assert sleeps == [6.0] * 4, "n-1 gaps: nothing before member 0, one gap before each later member"


def test_zero_gap_never_sleeps():
    sleeps: list[float] = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = team._staggered_submit(ex, lambda i: i, 3, 0.0, sleep=sleeps.append)
        assert [f.result() for f in futs] == [0, 1, 2]
    assert sleeps == []


def test_collect_members_returns_done_and_names_the_stuck():
    """2026-09-19: a DNS blip during a 328-sandbox teardown left member threads hung in Modal API calls,
    and an unbounded wait held the whole team: no final mirror, no results.jsonl."""
    release = threading.Event()

    def member(i):
        if i == 1:
            release.wait()          # a wedged thread: never returns on its own
        return ("agent_%d" % i, i)

    said = []
    ex = ThreadPoolExecutor(max_workers=3)
    try:
        futures = [ex.submit(member, i) for i in range(3)]
        done, stuck = team._collect_members(futures, ["agent_0", "agent_1", "agent_2"],
                                            deadline_s=0.5, say=said.append)
        assert sorted(r[0] for r in done) == ["agent_0", "agent_2"]
        assert stuck == [1]
        assert any("agent_1" in m and "wedged" in m for m in said), said
    finally:
        release.set()
        ex.shutdown(wait=True)


def test_collect_members_no_deadline_hit_returns_everything():
    ex = ThreadPoolExecutor(max_workers=2)
    try:
        futures = [ex.submit(lambda i=i: ("agent_%d" % i, i)) for i in range(4)]
        done, stuck = team._collect_members(futures, [f"agent_{i}" for i in range(4)],
                                            deadline_s=30, say=lambda _m: None)
        assert stuck == [] and sorted(r[1] for r in done) == [0, 1, 2, 3]
    finally:
        ex.shutdown(wait=True)


def test_collect_members_drops_a_crashed_thread_without_sinking_the_team():
    def member(i):
        if i == 0:
            raise RuntimeError("boom before recording")
        return ("agent_%d" % i, i)

    said = []
    ex = ThreadPoolExecutor(max_workers=2)
    try:
        futures = [ex.submit(member, i) for i in range(2)]
        done, stuck = team._collect_members(futures, ["agent_0", "agent_1"], deadline_s=30, say=said.append)
        assert [r[0] for r in done] == ["agent_1"] and stuck == []
        assert any("crashed" in m for m in said)
    finally:
        ex.shutdown(wait=True)


def test_wedged_member_is_recorded_from_its_volume_verdict(tmp_path):
    store = LocalRunStore(tmp_path / "run")
    paths = store.init_trial("base__agent_2")
    (paths.verifier_logs / "reward.json").write_text(json.dumps({"reward": 0.3, "metrics": {"score": 30.0}}))
    said = []
    me, trial_id, _p, status, usage, *_rest, grade = team._wedged_member(
        "agent_2", "base__agent_2", store, started=0.0, say=said.append)
    assert (me, trial_id, status) == ("agent_2", "base__agent_2", "timeout") and "wedged" in usage
    assert grade[:2] == (0.3, 30.0), "the score falls back to metrics.score"
    *_, status, usage, _s, _sa, _w, grade = team._wedged_member("agent_1", "base__agent_1", store,
                                                                 started=0.0, say=said.append)
    assert status == "error" and grade is None and "error" in usage


def _subs(rows):
    return "\n".join(json.dumps(r) for r in rows)


class _FakeStore:
    """read_text over an in-memory map keyed by run-store-relative path."""

    def __init__(self, files: dict[str, str]):
        self._files = files

    def read_text(self, rel):
        return self._files.get(rel)


def test_crossing_fill_stages_last_valid_snapshot(tmp_path):
    class _T:
        artifact = "/app/solution.cpp"

    files = {
        "base__agent_0/agent_logs/agent/submissions.jsonl": _subs([
            {"submission_uuid": "m1", "score": 0.70, "valid": True, "snapshot": "runs/m1.cpp"},
            {"submission_uuid": "m2", "score": 0.10, "valid": True, "snapshot": "runs/m2.cpp"},
            {"submission_uuid": "m3", "score": 0.0, "valid": False, "snapshot": "runs/m3.cpp"},
        ]),
        "base__agent_0/agent_logs/agent/runs/m1.cpp": "// ME older",
        "base__agent_0/agent_logs/agent/runs/m2.cpp": "// ME newest",
    }
    store = _FakeStore(files)
    paths = types.SimpleNamespace(agent_logs_rel="base__agent_0/agent_logs")
    # missing artifact + submissions -> both staged from the volume; artifact = LAST valid snapshot
    crossed = team._crossing_fill(store, paths, tmp_path, _T(), {})
    assert team.SUBMISSIONS in crossed, "submissions.jsonl staged from the volume"
    assert Path(crossed["/app/solution.cpp"]).read_text() == "// ME newest", "artifact = newest valid snapshot"
    # an already-complete crossing is untouched; no submissions on the volume -> nothing to fill
    pre = {"/app/solution.cpp": "x", team.SUBMISSIONS: "y"}
    assert team._crossing_fill(store, paths, tmp_path, _T(), dict(pre)) == pre
    assert team._crossing_fill(_FakeStore({}), paths, tmp_path, _T(), {}) == {}
