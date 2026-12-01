"""An orchestrated team (team.run_team, channel="orchestrator"), without sandboxes.

Covers:
  1. the team end to end over fake sandboxes (team_fakes.py) against the real channel service: the
     roster is registered before any sandbox starts; agent_0 orchestrates (no verifier, no grade,
     role-typed prompt, resume prompt and re-seed note) and agent_1..k-1 are graded workers; the rows
     carry role; the summary counts the channel's messages per worker;
  2. a channel service that cannot open the roster aborts the run before any sandbox starts;
  3. the `team:` YAML knobs (orchestrator_wait_s, orchestrator_idle_wake_s) and their bounds;
  4. role-typed prompt composition.

The channel itself (routes, orch.py) is covered in test_channel_server.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from team_fakes import FakeBackend, fake_members

from agentteams import team
from agentteams.agents.cli_agent import CliAgent
from agentteams.agents.prompt import (
    compose_orchestrator_instruction,
    compose_worker_instruction,
    resume_instruction,
)
from agentteams.channels import ORCH_TOOL, ChannelRef
from agentteams.experiment import load_experiment
from agentteams.stores import layout
from agentteams.stores.local import LocalRunStore
from agentteams.task import load_task

ROOT = Path(__file__).resolve().parents[1]
KDA = ROOT / "tasks/kernelbench/kda-chunk-forward"
AGENT = CliAgent(cli="claude", model="Qwen/Qwen3.8-27B", base_url="https://model.example", websearch=False)


# --------------------------------------------------------------------------- 1. the team

def test_orchestrated_team_end_to_end(channel_service, tmp_path):
    task = load_task(KDA)
    store = LocalRunStore(tmp_path / "run", run_id="g/run")
    trials, said = [], []
    with fake_members({}) as (calls, launches):
        summary = team.run_team(task, AGENT, FakeBackend(channel_service), run_store=store, size=3,
                                channel="orchestrator", agent_timeout_s=3600, orchestrator_wait_s=300,
                                orchestrator_idle_wake_s=30, on_trial=trials.append, on_event=said.append)
    base = layout.trial_id(task.id, AGENT.name)
    workers = ["agent_1", "agent_2"]
    assert launches == {"agent": 3, "verifier": 2}, "the orchestrator gets no verifier: it is not graded"
    assert "orchestrator: channel open — agent_0 orchestrates agent_1, agent_2" in said
    assert {c["orch_state_at_launch"] for c in calls.values()} == {200}, \
        "the roster is registered before any member starts"

    bus_url = calls["agent_0"]["env"]["BUS_URL"]
    orch_env = {"BUS_URL": bus_url, "ORCH_ID": "agent_0", "ORCH_WAIT_S": "300", "ORCH_IDLE_WAKE_S": "30",
                "ORCH_BUDGET_S": "3600"}
    assert calls["agent_0"]["env"] == {"AGENT_ID": "agent_0", **orch_env}, "no judge for the orchestrator"
    assert calls["agent_0"]["instruction"] == compose_orchestrator_instruction(
        task.instruction, me="agent_0", workers=workers, wait_min=5)
    assert calls["agent_0"]["resume_prompt"] == resume_instruction(team.ORCH_RESUME_PROMPT)
    assert calls["agent_0"]["reseed_note"] == team.ORCH_RESEED_NOTE
    for me in workers:
        c = calls[me]
        assert c["env"] == {"JUDGE_URL": "http://judge:8082", "AGENT_ID": me, **orch_env}, c["env"]
        assert c["instruction"] == compose_worker_instruction(task.instruction, me=me, orchestrator="agent_0",
                                                              n_workers=2, wait_min=5)
        assert c["resume_prompt"] == resume_instruction(team.WORKER_RESUME_PROMPT)
        assert c["reseed_note"] == team.WORKER_RESEED_NOTE
    for c in calls.values():
        assert c["mounts"] == [ORCH_TOOL] and c["preempt_restart"] is True and c["max_turns"] == 600

    # rows: the orchestrator row records its usage and status only; workers are graded
    by = {t.agent["member"]: t for t in trials}
    assert [t.id for t in trials] == [f"{base}__agent_{i}" for i in range(3)]
    assert by["agent_0"].agent == {**AGENT.spec(), "member": "agent_0", "team_size": 3,
                                   "channel": "orchestrator", "role": "orchestrator"}
    assert (by["agent_0"].status, by["agent_0"].reward, by["agent_0"].score) == ("success", 0.0, None)
    for me in workers:
        assert by[me].agent["role"] == "worker" and by[me].score == 40.0 + int(me[-1])

    rows = [json.loads(x) for x in store.read_text(f"bus/{base}/orch/messages.jsonl").splitlines()]
    assert rows[0]["kind"] == "open" and rows[0]["orchestrator"] == "agent_0" and rows[0]["workers"] == workers
    assert summary["orchestrator"] == {
        "orchestrator": "agent_0", "workers": workers, "messages": 3, "assign": 1, "report": 2, "note": 0,
        "per_worker": {"agent_1": {"assigns": 1, "reports": 1}, "agent_2": {"assigns": 1, "reports": 1}}}
    assert summary["best_member"] == f"{base}__agent_2" and summary["best_score"] == 42.0
    assert summary["channel"] == "orchestrator" and summary["total_cost_usd"] == 4.5


# --------------------------------------------------------------------------- 2. no roster, no launch

class _NoOrchRoutes(ChannelRef):
    """A channel service without the /orch routes (or one that is down when the roster opens)."""

    def orch_open(self, orchestrator, workers, *, attempts=3):
        return None


def test_a_service_that_cannot_open_the_roster_aborts_before_any_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(team, "open_channel", lambda backend, *, namespace, say: _NoOrchRoutes(url="http://x/ns"))
    with fake_members({}) as (calls, launches):
        with pytest.raises(SystemExit, match="could not open the channel .service unreachable"):
            team.run_team(load_task(KDA), AGENT, FakeBackend("http://unused"), run_dir=tmp_path / "run", size=3,
                          channel="orchestrator", agent_timeout_s=60, on_trial=lambda _t: None)
    assert calls == {} and launches == {"agent": 0, "verifier": 0}
    assert not list((tmp_path / "run").glob("bus/*/launch.json")), "no launch record: nothing was launched"


# --------------------------------------------------------------------------- 3. YAML knobs

def _team(tmp_path: Path, block: str):
    p = tmp_path / "spec.yaml"
    p.write_text("name: orch_test\ntasks: [edgebench/borden-source-inversion]\n"
                 "agent: {cli: claude, model: claude-sonnet-5, websearch: false}\nbackend: modal\n"
                 f"team: {block}\n")
    return load_experiment(p, tasks_dir=ROOT / "tasks").team


def test_orchestrator_knobs_parse_and_validate(tmp_path):
    t = _team(tmp_path, "{size: 5, channel: orchestrator, orchestrator_wait_s: 300}")
    assert t.channel == "orchestrator" and t.size == 5 and t.orchestrator_wait_s == 300
    t = _team(tmp_path, "{size: 5, channel: orchestrator}")
    assert t.orchestrator_wait_s == 240, "default: a 4-minute wait"
    assert t.orchestrator_idle_wake_s == 60, "idle wake defaults on"
    t = _team(tmp_path, "{size: 5, channel: orchestrator, orchestrator_idle_wake_s: 0}")
    assert t.orchestrator_idle_wake_s == 0, "0 = inbox-only control arm"
    for bad in ("{size: 1, channel: orchestrator}",                                            # needs a worker
                "{size: 5, channel: orchestrator, orchestrator_wait_s: 2}",                     # 5..1200
                "{size: 5, channel: orchestrator, orchestrator_wait_s: 5000}",
                "{size: 5, channel: orchestrator, orchestrator_idle_wake_s: -1}",               # 0..wait_s
                "{size: 5, channel: orchestrator, orchestrator_wait_s: 60, orchestrator_idle_wake_s: 120}"):
        with pytest.raises(ValueError):
            _team(tmp_path, bad)


# --------------------------------------------------------------------------- 4. prompts

def test_role_prompts():
    o = compose_orchestrator_instruction("TASK TEXT", me="agent_0", workers=["agent_1", "agent_2"], wait_min=4)
    assert o.startswith("TASK TEXT") and "ORCHESTRATOR of a 3-agent team" in o
    assert "agent_1, agent_2" in o and "orch.py assign" in o and "4 minutes" in o
    assert "Your own workspace is not graded" in o
    w = compose_worker_instruction("TASK TEXT", me="agent_2", orchestrator="agent_0", n_workers=2, wait_min=4)
    assert w.startswith("TASK TEXT") and "WORKER in a 3-agent team" in w and "`agent_2`" in w
    assert "orch.py report" in w and "orch.py wait" in w and "do not start work of your own choosing" in w
    assert "comm.py" not in o and "comm.py" not in w and "forum" not in o.lower() and "forum" not in w.lower()
    r_o = resume_instruction(team.ORCH_RESUME_PROMPT)
    r_w = resume_instruction(team.WORKER_RESUME_PROMPT)
    assert "orch.py status" in r_o and "orch.py wait" in r_w and "solution.py" not in r_w
    assert "history --full" in team.ORCH_RESEED_NOTE and "history --full" in team.WORKER_RESEED_NOTE
