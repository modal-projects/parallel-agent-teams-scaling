"""A restarted runner must never re-run its team (the 2026-10-02 incident).

Modal restarted the runner call (same fc- id) ~10 min after its 10 members had finished their
12 h agent phases, before the close-out wrote results.jsonl. cli re-attached to its run dir
(_resumable_run_store -> resume()), found no finished trial, and the team ran all 10 members again for
another 12 h (~$2.4k), overwriting the first execution's trial dirs.

Each test drives runner.execute_teams twice on one local run store with the same runner call id:
the first execution runs the real run_team over fake sandboxes (team_fakes.py, against the real
channel service) and is killed by an injected fault; the second execution is the restart. Covered:
  1. every member finished: the restart launches nothing, rebuilds every row from member_result.json,
     re-mirrors the forum from the ORIGINAL namespace, heartbeat `finished`;
  2. killed mid-close-out (one row already recorded): the restart adds the rest, no duplicate row;
  3. members without a durable result: the restart launches nothing and refuses loudly —
     NEEDS_RECOVERY.json, heartbeat `needs_recovery` (not `error`, which every scheduler relaunches);
  4. a rebuild that fails still ends as `needs_recovery`, never as a relaunchable `error`;
  5. restart detection fails closed: a Volume outage raises, and a failed dir listing no longer hides
     the restart (it used to let init_run() wipe the run dir and re-run the team);
  6. killed before the team's launch record (no sandbox started): the restart launches it normally,
     also for the later teams of a multi-task yaml;
  7. a member the close-out recorded as wedged keeps that verdict across a restart.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from pathlib import Path

import pytest
import yaml
from team_fakes import FakeBackend, fake_members, post

from agentteams import runner, team
from agentteams.experiment import load_experiment
from agentteams.stores import LocalRunStore, layout
from agentteams.team import TeamNeedsRecovery

ROOT = Path(__file__).resolve().parents[1]
CALL_ID = "fc-01M3WDE71G1TWRXRFKB5FHTCAZ"   # one Modal call id across both executions
GROUP, RUN = "teams", "forum3_kda_r01__claude-Qwen-Qwen3.8-27B"
SPEC = """
name: forum3_kda_r01
group: teams
tasks: [kernelbench/kda-chunk-forward]
variant: forum3-qwen
agent: {cli: claude, model: Qwen/Qwen3.8-27B, websearch: false}
agent_timeout_s: 60
backend: modal
team: {size: 3, channel: forum}
"""
MEMBERS = ["agent_0", "agent_1", "agent_2"]
TRACE = "the first execution's agent trace\n"
TASK_ID = "kernelbench/kda-chunk-forward-forum3-qwen"   # the recorded (variant) task id
AGENT_NAME = "claude-Qwen/Qwen3.8-27B"


class _Killed(BaseException):
    """Modal killing the runner container (BaseException: no harness handler may swallow it)."""


def _store_factory(results_dir: Path, *, die_after: int | None = None, die_on_write: str | None = None,
                   fail_appends: bool = False, hide_dirs: bool = False, config_unreadable: bool = False):
    """A runner.make_run_store stand-in: local stores under results_dir, with the faults a test needs.

    die_after          the runner is killed at the results.jsonl append after that many rows
    die_on_write       ... killed when it writes a file whose path ends with this
    fail_appends       every results.jsonl append raises an ordinary error (a failed Volume write)
    hide_dirs          has_data() reads False (a failed Volume listing reads as an empty dir)
    config_unreadable  the strict config.json read raises (a Volume outage)
    """
    rows = [0]

    class _Store(LocalRunStore):
        def append_trial(self, trial):
            if fail_appends:
                raise RuntimeError("Volume write failed")
            if die_after is not None and rows[0] >= die_after:
                raise _Killed("Modal restarted the runner before results.jsonl was written")
            rows[0] += 1
            super().append_trial(trial)

        def write_text(self, rel_path: str, text: str) -> None:
            if die_on_write is not None and rel_path.endswith(die_on_write):
                raise _Killed(f"Modal restarted the runner while it wrote {rel_path}")
            super().write_text(rel_path, text)

        def has_data(self) -> bool:
            return False if hide_dirs else super().has_data()

        def read_text_strict(self, rel_path: str):
            if config_unreadable and rel_path == layout.CONFIG_FILE:
                raise OSError("Volume unavailable")
            return super().read_text_strict(rel_path)

    return lambda _backend_name, run_name, group: _Store.from_results_dir(results_dir, run_name, group)


@contextlib.contextmanager
def _execution(results_dir: Path, bus_url: str, **faults):
    """One runner execution: cli's backend + store factories pointed at fakes, the sandbox seams
    faked (team_fakes.fake_members), and every agent / verifier launch counted. Each fake member also
    writes its agent trace into its trial dir, so a wipe would show."""
    saved = (runner.make_backend, runner.make_run_store)
    runner.make_backend = lambda _name: FakeBackend(bus_url)
    runner.make_run_store = _store_factory(results_dir, **faults)
    try:
        with fake_members({}, score=lambda _me: 42.0) as (calls, launches):
            phase1 = team.run_agent_phase

            def traced_phase1(task, agent, backend, **kw):
                (kw["agent_logs"] / "agent").mkdir(parents=True, exist_ok=True)
                (kw["agent_logs"] / "agent" / "agent_output.log").write_text(TRACE)
                return phase1(task, agent, backend, **kw)

            team.run_agent_phase = traced_phase1
            yield calls, launches
    finally:
        runner.make_backend, runner.make_run_store = saved


def _run(spec_path: Path) -> int:
    """What runner.run_spec does for this yaml, with the runner's Modal call id stamped in."""
    exp = load_experiment(spec_path, tasks_dir=ROOT / "tasks")
    config = runner.run_config(RUN, GROUP, specs=exp.specs, workers=1, backend=exp.backend, team=exp.team,
                             spec_path=str(spec_path), raw_doc=yaml.safe_load(spec_path.read_text()),
                             mode="forum3_kda_r01")
    config["runner"]["modal_call_id"] = CALL_ID
    return runner.execute_teams(exp, RUN, workers=1, group=GROUP, config=config)


def _first_execution(d: Path, base_url: str, *, launched: int = 3, **faults) -> dict:
    """Run the first execution until a fault kills its runner (by default in the close-out, after
    its `launched` members finished). Returns the fake members' calls."""
    with _execution(d / "results", base_url, **faults) as (calls, launches):
        with pytest.raises(_Killed):
            _run(d / "spec.yaml")
    assert len(calls) == min(launched, 3) and launches == {"agent": launched, "verifier": launched}, \
        (calls, launches)
    return calls


def _rows(run_dir: Path) -> list[dict]:
    return [json.loads(x) for x in (run_dir / layout.RESULTS_FILE).read_text().splitlines() if x.strip()]


def _setup(d: Path, spec: str = SPEC):
    (d / "spec.yaml").write_text(spec)
    return d / "results" / GROUP / RUN


def _launch_file(task_id: str) -> str:
    """The team's launch record path, relative to the run dir."""
    return f"bus/{layout.trial_id(task_id, AGENT_NAME)}/{layout.TEAM_LAUNCH_FILE}"


def test_restart_after_members_finished_rebuilds_rows_without_relaunch(channel_service, tmp_path):
    d = tmp_path
    run_dir = _setup(d)
    first = _first_execution(d, channel_service, die_after=0)
    assert _rows(run_dir) == [], "the incident: the first execution died before any row landed"
    member_dirs = sorted(p for p in run_dir.iterdir() if p.is_dir() and "__agent_" in p.name)
    assert len(member_dirs) == 3
    for p in member_dirs:
        rec = json.loads((p / layout.MEMBER_RESULT_FILE).read_text())
        assert rec["status"] == "success" and rec["grade"][:2] == [0.5, 42.0], rec
        assert rec["task_id"] == TASK_ID and rec["agent"]["member"] == p.name.rsplit("__", 1)[-1], rec
    launch = json.loads(next(run_dir.glob(f"bus/*/{layout.TEAM_LAUNCH_FILE}")).read_text())
    assert launch["members"] == MEMBERS
    assert launch["bus_url"] == first["agent_0"]["env"]["BUS_URL"], "the launch record keeps the salted ns"
    # A post made after the first execution's last mirror: only the ORIGINAL namespace has it.
    post(first["agent_0"]["env"]["BUS_URL"] + "/forum/post",
         {"author": "agent_2", "uuid": "late", "title": "late post", "body": "?"})

    with _execution(d / "results", channel_service) as (calls, launches):
        rc = _run(d / "spec.yaml")
    assert rc == 0
    assert calls == {} and launches == {"agent": 0, "verifier": 0}, \
        f"a restart must not relaunch any sandbox: {launches}"

    rows = _rows(run_dir)
    assert sorted(r["id"] for r in rows) == sorted(p.name for p in member_dirs), rows
    for r in rows:
        assert r["status"] == "success" and r["score"] == 42.0 and r["reward"] == 0.5, r
        assert r["usage"].get("recovered_after_restart"), "a rebuilt row says so"
        assert r["agent"]["member"] in MEMBERS and r["agent"]["channel"] == "forum" and r["agent"]["team_size"] == 3
        assert r["task_id"] == TASK_ID, "the variant id is kept"
    for p in member_dirs:
        assert (p / "agent_logs/agent/agent_output.log").read_text() == TRACE, f"{p.name} was wiped"
    hb = json.loads((run_dir / layout.HEARTBEAT_FILE).read_text())
    assert hb["status"] == "finished" and hb["trials_done"] == 3, hb
    assert not (run_dir / layout.RECOVERY_FILE).exists()
    mirror = [json.loads(x) for x in next(run_dir.glob("bus/*/forum/posts.jsonl")).read_text().splitlines()]
    assert "late post" in [r.get("title") for r in mirror], "re-mirrored from the original namespace"
    summary = json.loads((run_dir / "bus/summary.json").read_text())[0]
    assert summary["restart_recovery"]["rebuilt"] == MEMBERS, summary["restart_recovery"]
    assert summary["restart_recovery"]["already_recorded"] == []
    assert summary["best_score"] == 42.0 and summary["channel_url"] == launch["bus_url"], summary


def test_restart_mid_close_out_adds_no_duplicate_rows(channel_service, tmp_path):
    d = tmp_path
    run_dir = _setup(d)
    _first_execution(d, channel_service, die_after=1)
    assert [r["agent"]["member"] for r in _rows(run_dir)] == ["agent_0"], "killed after one row"
    with _execution(d / "results", channel_service) as (calls, launches):
        assert _run(d / "spec.yaml") == 0
    assert calls == {} and launches == {"agent": 0, "verifier": 0}
    rows = _rows(run_dir)
    assert sorted(r["agent"]["member"] for r in rows) == MEMBERS, f"one row per member: {rows}"
    assert not rows[0]["usage"].get("recovered_after_restart"), "the recorded row is left as it was"
    summary = json.loads((run_dir / "bus/summary.json").read_text())[0]
    assert summary["restart_recovery"]["already_recorded"] == ["agent_0"]
    assert summary["restart_recovery"]["rebuilt"] == ["agent_1", "agent_2"]
    assert summary["best_score"] == 42.0, "the recorded member still counts in the summary"


def test_restart_without_member_results_refuses_and_marks_the_run(channel_service, tmp_path):
    d = tmp_path
    run_dir = _setup(d)
    _first_execution(d, channel_service, die_after=0)
    dirs = {p.name.rsplit("__", 1)[-1]: p for p in run_dir.iterdir() if "__agent_" in p.name}
    (dirs["agent_1"] / layout.MEMBER_RESULT_FILE).unlink()               # still running when it died
    (dirs["agent_2"] / layout.MEMBER_RESULT_FILE).write_text('{"status"')  # a torn write
    # A verdict file on the volume is NOT a durable result: on shared-judge tasks every in-trial
    # self-check rewrites it.
    (dirs["agent_1"] / "verifier_logs" / "reward.json").write_text(json.dumps({"reward": 0.4, "score": 40.0}))

    with _execution(d / "results", channel_service) as (calls, launches):
        with pytest.raises(TeamNeedsRecovery) as e:
            _run(d / "spec.yaml")
    assert "NEEDS MANUAL RECOVERY" in str(e.value) and "agent_1, agent_2" in str(e.value), e.value
    assert calls == {} and launches == {"agent": 0, "verifier": 0}, \
        f"a refused restart must not relaunch any sandbox: {launches}"
    assert _rows(run_dir) == []
    hb = json.loads((run_dir / layout.HEARTBEAT_FILE).read_text())
    # A scheduler relaunches an `error` run: the refusal must not read as one.
    assert hb["status"] == "needs_recovery" and "TeamNeedsRecovery" in hb["error"], hb
    report = json.loads((run_dir / layout.RECOVERY_FILE).read_text())
    assert report["missing"] == ["agent_1", "agent_2"] and report["finished"] == ["agent_0"], report
    assert report["run"] == f"{GROUP}/{RUN}" and len(report["next_steps"]) == 3
    assert f"run={RUN}" in report["next_steps"][0], "names the tag that finds the leftover sandboxes"
    assert "reward.json" in report["next_steps"][1] and "finished" in report["next_steps"][2]
    for p in dirs.values():
        assert (p / "agent_logs/agent/agent_output.log").read_text() == TRACE, f"{p.name} was wiped"


def test_restart_whose_rebuild_fails_refuses_instead_of_erroring(channel_service, tmp_path):
    # An `error` heartbeat is relaunched by every scheduler, so a failure while rebuilding the rows must
    # still end as needs_recovery.
    d = tmp_path
    run_dir = _setup(d)
    _first_execution(d, channel_service, die_after=0)
    with _execution(d / "results", channel_service, fail_appends=True) as (calls, launches):
        with pytest.raises(TeamNeedsRecovery, match=r"rebuilding the rows failed \(RuntimeError: Volume write failed\)"):
            _run(d / "spec.yaml")
    assert launches == {"agent": 0, "verifier": 0}
    assert json.loads((run_dir / layout.HEARTBEAT_FILE).read_text())["status"] == "needs_recovery"
    assert json.loads((run_dir / layout.RECOVERY_FILE).read_text())["finished"] == MEMBERS


def test_restart_detection_fails_closed(channel_service, tmp_path):
    d = tmp_path
    run_dir = _setup(d)
    _first_execution(d, channel_service, die_after=0)
    results = sorted(run_dir.glob(f"*__agent_*/{layout.MEMBER_RESULT_FILE}"))
    assert len(results) == 3
    # A Volume outage on the config read: the restart must not be taken for a fresh launch.
    with _execution(d / "results", channel_service, config_unreadable=True) as (calls, launches):
        with pytest.raises(OSError, match="Volume unavailable"):
            _run(d / "spec.yaml")
    assert launches == {"agent": 0, "verifier": 0} and _rows(run_dir) == []
    assert all(p.exists() for p in results), "the first execution's dir was not wiped"
    # A failed Volume listing (has_data() reads False) used to hide the restart: init_run() then
    # wiped the run dir and the team ran again.
    with _execution(d / "results", channel_service, hide_dirs=True) as (calls, launches):
        assert _run(d / "spec.yaml") == 0
    assert launches == {"agent": 0, "verifier": 0}, launches
    assert sorted(r["agent"]["member"] for r in _rows(run_dir)) == MEMBERS


def test_restart_before_the_launch_record_launches_the_team(channel_service, tmp_path):
    # Killed after the channel setup but before the launch record: no sandbox had started, so the
    # restart launches the team instead of refusing it.
    d = tmp_path
    run_dir = _setup(d)
    _first_execution(d, channel_service, launched=0, die_on_write=layout.TEAM_LAUNCH_FILE)
    with _execution(d / "results", channel_service) as (calls, launches):
        assert _run(d / "spec.yaml") == 0
    assert sorted(calls) == MEMBERS and launches == {"agent": 3, "verifier": 3}, launches
    rows = _rows(run_dir)
    assert sorted(r["agent"]["member"] for r in rows) == MEMBERS
    assert not any(r["usage"].get("recovered_after_restart") for r in rows), "a normal run, not a rebuild"
    assert json.loads((run_dir / layout.HEARTBEAT_FILE).read_text())["status"] == "finished"


def test_multi_task_restart_keeps_the_done_team_and_launches_the_next(channel_service, tmp_path):
    # One runner can run several teams in sequence (a multi-task yaml at workers: 1). Killed as the
    # second was about to launch, the restart must leave the first alone and launch the second, not
    # refuse it.
    second = "kernelbench/swinmlp-bf16-forum3-qwen"
    spec = SPEC.replace("tasks: [kernelbench/kda-chunk-forward]",
                        "tasks: [kernelbench/kda-chunk-forward, kernelbench/swinmlp-bf16]")
    d = tmp_path
    run_dir = _setup(d, spec)
    _first_execution(d, channel_service, die_on_write=_launch_file(second))
    assert [r["task_id"] for r in _rows(run_dir)] == [TASK_ID] * 3, "the first team is recorded"
    with _execution(d / "results", channel_service) as (calls, launches):
        assert _run(d / "spec.yaml") == 0
    assert launches == {"agent": 3, "verifier": 3}, "only the second team launches"
    assert sorted(r["task_id"] for r in _rows(run_dir)) == [TASK_ID] * 3 + [second] * 3
    first, nxt = json.loads((run_dir / "bus/summary.json").read_text())
    assert first["restart_recovery"]["already_recorded"] == MEMBERS and first["best_score"] == 42.0
    assert "restart_recovery" not in nxt and nxt["best_score"] == 42.0


def test_restart_keeps_the_close_out_verdict_of_a_wedged_member(channel_service, tmp_path, monkeypatch):
    # 2026-09-19: Modal API calls hung some member threads past the deadline; the close-out recorded
    # them from the volume. A restart during that close-out must keep that verdict, not refuse.
    release = threading.Event()
    monkeypatch.setattr(team, "FINALIZE_GRACE_S", 0)   # the close-out stops waiting at the member budget (1 s)
    try:
        d = tmp_path
        run_dir = _setup(d, SPEC.replace("agent_timeout_s: 60", "agent_timeout_s: 1"))
        with _execution(d / "results", channel_service, die_after=0) as (calls, launches):
            phase1 = team.run_agent_phase

            def wedging_phase1(task, agent, backend, **kw):
                if kw["extra_env"]["AGENT_ID"] == "agent_2":   # a hung Modal call, past the deadline
                    verdict = kw["agent_logs"].parent / "verifier_logs" / "reward.json"
                    verdict.write_text(json.dumps({"reward": 0.3, "score": 30.0}))
                    release.wait(30)
                return phase1(task, agent, backend, **kw)

            team.run_agent_phase = wedging_phase1
            with pytest.raises(_Killed):
                _run(d / "spec.yaml")
        marker = run_dir / f"{layout.trial_id(TASK_ID, AGENT_NAME)}__agent_2" / layout.MEMBER_RESULT_FILE
        rec = json.loads(marker.read_text())
        assert (rec["status"], rec["grade"][1]) == ("timeout", 30.0), rec

        with _execution(d / "results", channel_service) as (calls, launches):
            assert _run(d / "spec.yaml") == 0
        assert launches == {"agent": 0, "verifier": 0}
        rows = {r["agent"]["member"]: r for r in _rows(run_dir)}
        assert (rows["agent_2"]["status"], rows["agent_2"]["score"]) == ("timeout", 30.0), rows["agent_2"]
        assert "wedged" in rows["agent_2"]["usage"]

        with fake_members({}):   # the hung thread finishes against fakes, not the real seams
            release.set()
            for _ in range(200):
                try:
                    if json.loads(marker.read_text())["status"] == "success":
                        break
                except ValueError:   # mid-write
                    pass
                time.sleep(0.05)
    finally:
        release.set()
