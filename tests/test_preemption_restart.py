"""Tests for snapshot-based preemption-restart in run_agent_phase.

A GPU sandbox can be reclaimed whole (preemption) — `sandbox_alive` False, /app + CLI session gone.
When `preempt_restart` is on (every team member sets it), the harness snapshots the FS at turn boundaries and,
on a preemption, recreates a fresh sandbox FROM the latest snapshot (codex resume reattaches) or — before
any snapshot exists — re-seeds a fresh session from the durable Volume best.

These drive run_agent_phase's OUTER restart loop directly by monkeypatching `_run_agent_turns` (so each
test scripts a segment's outcome + whether a boundary snapshot was taken) and asserting the exact sequence
of sandbox (re)creations. No cloud spend.
"""

import tempfile
import time
from pathlib import Path

import pytest

from agentteams import trial as trial_mod


@pytest.fixture(autouse=True)
def _no_time_budget_line(monkeypatch):
    # The instruction is asserted on below; keep it free of the time-budget line.
    monkeypatch.setattr(trial_mod, "TIME_BUDGET_PROMPT", False)


# --------------------------------------------------------------------------- fakes

class _Handle:
    """A scripted sandbox handle. `script` = (timed_out, turns, last_exit, take_snapshot);
    `sandbox_alive` is what exit_detail reports (False => a preemption / whole-sandbox loss)."""
    def __init__(self, script, sandbox_alive):
        self.timed_out, self.turns, self.last_exit, self.take_snapshot = script
        self.sandbox_alive = sandbox_alive
        self.exit_code = self.last_exit
        self.snapshots = 0
        self.stopped = False

    def exit_detail(self):
        return {"exit_code": self.last_exit, "sandbox_alive": self.sandbox_alive}

    def snapshot_filesystem(self, timeout=300):
        self.snapshots += 1
        return f"SNAP-{id(self)}"

    def oom_killed(self):
        return False

    def logs(self):
        return ""

    def export(self, paths, dest):
        return {}

    def stop(self):
        self.stopped = True


class _Backend:
    """Hands out scripted handles in creation order; records which method made each sandbox."""
    supports_resume = True

    def __init__(self, handles):
        self._q = list(handles)
        self.creates = []   # [(method, handle)] in creation order

    def _next(self, method):
        h = self._q.pop(0)
        self.creates.append((method, h))
        return h

    def start(self, *a, **k):
        return self._next("start")

    def start_from_snapshot(self, *a, **k):
        return self._next("snapshot")


class _Agent:
    def extra_mounts(self, task):
        return []

    def command(self, task):
        return ["turn0"]

    def resume_command(self, task):
        return ["resume"]

    def secrets(self):
        return {}

    def spec(self):
        return {"cli": "codex", "model": "gpt-5.5"}


class _Task:
    id = "kernelbench/kda-chunk-forward"
    instruction = "write a faster kernel"
    agent_timeout_s = 1000
    resources = {"gpus": 1, "gpu_type": "H100!"}
    agent_env = {}
    workspace = []
    artifact = "/app/best/solution.py"


# --------------------------------------------------------------------------- harness

def _run(handles, *, preempt_restart=True, snapshot_every_s=0, max_restarts=None):
    """Patch _run_agent_turns with a scripted driver and run run_agent_phase's restart loop."""
    saved = {
        "turns": trial_mod._run_agent_turns,
        "every": trial_mod.SNAPSHOT_EVERY_S,
        "cap": trial_mod.RESUME_MAX_RESTARTS,
    }
    trial_mod.SNAPSHOT_EVERY_S = snapshot_every_s          # 0 => every boundary may snapshot
    if max_restarts is not None:
        trial_mod.RESUME_MAX_RESTARTS = max_restarts

    def fake_turns(backend, h, agent, task, *, budget, phase, resume_prompt_text="",
                   max_turns=None, on_boundary=None, stop_event=None):
        if h.take_snapshot and on_boundary:
            on_boundary(h, 1)   # simulate a clean turn boundary -> snapshot populates snap_cell
        return (h.timed_out, h.turns, h.last_exit)

    trial_mod._run_agent_turns = fake_turns
    backend = _Backend(handles)
    try:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            status, usage, _ = trial_mod.run_agent_phase(
                _Task(), _Agent(), backend, net=None, tdir=d, agent_logs=d / "logs",
                artifacts=d / "art", agent_timeout_s=1000, judge_on=False,
                resume_prompt="KEEP-GOING", preempt_restart=preempt_restart,
            )
            instruction_txt = (d / "instruction.md").read_text(encoding="utf-8")
        return backend, status, usage, instruction_txt
    finally:
        trial_mod._run_agent_turns = saved["turns"]
        trial_mod.SNAPSHOT_EVERY_S = saved["every"]
        trial_mod.RESUME_MAX_RESTARTS = saved["cap"]


# --------------------------------------------------------------------------- tests

def test_preemption_with_snapshot_recreates_and_resumes():
    # seg0: a boundary snapshot is taken, then the sandbox is reclaimed (alive=False) -> restart
    # seg1 (on the recreated sandbox): finishes cleanly.
    h0 = _Handle((False, 3, 137, True), sandbox_alive=False)
    h1 = _Handle((False, 5, 0, False), sandbox_alive=True)
    backend, status, usage, _ = _run([h0, h1])
    assert [m for m, _ in backend.creates] == ["start", "snapshot"], \
        f"initial sandbox via start, restart via start_from_snapshot: {[m for m, _ in backend.creates]}"
    assert h0.snapshots == 1, "a boundary snapshot was taken on the original sandbox"
    assert h0.stopped, "the reclaimed handle is stopped before recreating"
    assert usage["preempt_restarts"] == 1 and usage["agent_turns"] == 8, usage
    assert status == "success", status
    print("ok: preemption WITH a snapshot -> recreate from snapshot (codex resume) + continue")


def test_preemption_without_snapshot_falls_back_to_reseed():
    # seg0: preempted on the very first turn, BEFORE any snapshot (take_snapshot=False).
    h0 = _Handle((False, 1, 137, False), sandbox_alive=False)
    h1 = _Handle((False, 4, 0, False), sandbox_alive=True)
    backend, status, usage, instruction_txt = _run([h0, h1])
    assert [m for m, _ in backend.creates] == ["start", "start"], \
        "no snapshot yet -> fallback recreates a FRESH sandbox via start (not start_from_snapshot)"
    assert h0.snapshots == 0
    assert trial_mod.RESEED_AFTER_PREEMPT_NOTE.split(".")[0] in instruction_txt, \
        "the fallback rewrites instruction.md to a re-seed note pointing at the durable Volume best"
    assert usage["preempt_restarts"] == 1 and status == "success"
    print("ok: preemption BEFORE any snapshot -> fresh sandbox re-seeded from the volume best (fallback B)")


def test_restart_cap_is_respected():
    # every segment preempts; the loop must stop at RESUME_MAX_RESTARTS, not loop forever.
    handles = [_Handle((False, 2, 137, True), sandbox_alive=False) for _ in range(5)]
    backend, status, usage, _ = _run(handles, max_restarts=3)
    assert usage["preempt_restarts"] == 3, f"capped at max_restarts=3: {usage.get('preempt_restarts')}"
    assert len(backend.creates) == 4, "initial sandbox + exactly 3 restarts = 4 creations"
    assert [m for m, _ in backend.creates] == ["start", "snapshot", "snapshot", "snapshot"]
    print("ok: a sandbox that preempts every time is bounded by RESUME_MAX_RESTARTS")


def test_restart_disabled_is_byte_identical():
    # preempt_restart off: even a preemption ends the phase with no restart, no snapshotting.
    h0 = _Handle((False, 2, 137, True), sandbox_alive=False)
    backend, status, usage, _ = _run([h0], preempt_restart=False)
    assert [m for m, _ in backend.creates] == ["start"], "no restart attempted when disabled"
    assert h0.snapshots == 0, "boundary hook is not wired when restart is off -> no snapshot cost"
    assert "preempt_restarts" not in usage, "no restart bookkeeping on the default path"
    print("ok: preempt_restart off -> single sandbox, no snapshots (existing runs unchanged)")


def test_clean_run_never_restarts():
    # a normal clean finish (no preemption) must not trigger any restart machinery.
    h0 = _Handle((True, 7, None, True), sandbox_alive=True)   # timed out = used the full budget
    backend, status, usage, _ = _run([h0])
    assert [m for m, _ in backend.creates] == ["start"], "a clean/timeout run uses one sandbox"
    assert "preempt_restarts" not in usage and status == "timeout"
    print("ok: a clean (non-preempted) run never restarts, even with snapshots enabled")


# --------------------------------------------------------------------------- _run_agent_turns boundary hook

class _TurnHandle:
    """Drives REAL _run_agent_turns: each wait() pops the next exit code; exit_detail reports the
    per-turn sandbox_alive (so a preemption turn looks like a whole-sandbox loss)."""
    def __init__(self, codes, alives):
        self._codes, self._alives = list(codes), list(alives)
        self._i = 0
        self.exit_code = None
        self.resumes = 0

    def wait(self, timeout_s):
        if self._i < len(self._codes):
            self.exit_code = self._codes[self._i]
            self._i += 1
            return False
        self.exit_code = None
        return True   # out of scripted turns -> timeout ends the loop

    def exit_detail(self):
        idx = min(self._i, len(self._alives)) - 1
        return {"sandbox_alive": self._alives[idx] if 0 <= idx < len(self._alives) else True}

    def resume(self, cmd):
        self.resumes += 1


def test_on_boundary_fires_on_clean_turns_only(monkeypatch):
    monkeypatch.setattr(trial_mod, "RESUME_MIN_TURN_S", 0)
    # turn0 clean, two clean resume turns, then timeout. All sandbox_alive -> a boundary each clean turn.
    h = _TurnHandle(codes=[0, 0, 0], alives=[True, True, True])
    seen = []
    timed_out, turns, last_exit = trial_mod._run_agent_turns(
        _Backend([]), h, _Agent(), task=None, budget=100_000, phase=lambda _m: None,
        max_turns=10, on_boundary=lambda hh, t: seen.append(t))
    assert seen == [1, 2, 3], f"a boundary fires after each clean turn (turn0 + 2 resumes): {seen}"
    print("ok: on_boundary fires once per clean turn boundary while the sandbox is alive")


def test_on_boundary_skips_preempted_turn(monkeypatch):
    monkeypatch.setattr(trial_mod, "RESUME_MIN_TURN_S", 0)
    # turn0 clean+alive (boundary #1), then a killed turn whose sandbox is GONE (preemption) -> no boundary.
    h = _TurnHandle(codes=[0, 137], alives=[True, False])
    seen = []
    timed_out, turns, last_exit = trial_mod._run_agent_turns(
        _Backend([]), h, _Agent(), task=None, budget=100_000, phase=lambda _m: None,
        max_turns=10, resume_prompt_text="KEEP", on_boundary=lambda hh, t: seen.append(t))
    assert seen == [1], f"only turn0 snapshots; the preemption turn (sandbox gone) is NOT snapshotted: {seen}"
    assert last_exit == 137, "the loop surfaces the preemption exit for run_agent_phase to act on"
    print("ok: on_boundary never fires for a preempted turn (no snapshot of a dead sandbox)")


# --------------------------------------------------------------------------- dedup: single log source

def test_dedup_no_agent_log_and_usage_from_output_log():
    """After the dedup: run_agent_phase writes NO trial-root agent.log, and usage is parsed from the
    durable agent_output.log (read via h.exec) — the single source of truth."""
    import tempfile as _tf
    CODEX = ('{"type":"token_count","info":{"total_token_usage":'
             '{"input_tokens":500,"output_tokens":100,"total_tokens":600}}}')

    class _LogHandle(_Handle):
        def exec(self, cmd, **k):
            class _R:
                returncode, stderr = 0, ""
                stdout = CODEX if "agent_output.log" in " ".join(cmd) else ""
            return _R()

    saved = trial_mod._run_agent_turns
    trial_mod._run_agent_turns = lambda *a, **k: (True, 1, None)  # one clean turn, used the budget
    try:
        with _tf.TemporaryDirectory() as d:
            d = Path(d)
            h = _LogHandle((True, 1, None, False), sandbox_alive=True)
            status, usage, _ = trial_mod.run_agent_phase(
                _Task(), _Agent(), _Backend([h]), net=None, tdir=d, agent_logs=d / "logs",
                artifacts=d / "art", agent_timeout_s=100, judge_on=False, resume_prompt="K")
            assert not (d / "agent.log").exists(), "no trial-root agent.log is written (dedup)"
            assert usage.get("total_tokens") == 600, f"usage parsed from agent_output.log: {usage}"
    finally:
        trial_mod._run_agent_turns = saved
    print("ok: dedup -> no agent.log; usage + trace sourced from the durable agent_output.log")


# ----------------------------------------------------------------- stall watchdog (hung-torchrun)

class _WedgeHandle:
    """A sandbox whose turn BLOCKS until something stop()s it — models a hung torchrun that wedges the
    node. exit_detail reports sandbox_alive=False once stopped (so the loop reads it as a preemption)."""
    def __init__(self):
        import threading as _th
        self.stopped = _th.Event()
        self.alive = True
        self.snapshots = 0
    def exit_detail(self): return {"sandbox_alive": self.alive}
    def snapshot_filesystem(self, timeout=300): self.snapshots += 1; return None
    def stop(self): self.alive = False; self.stopped.set()
    def oom_killed(self): return False
    def logs(self): return ""
    def export(self, paths, dest): return {}
    def exec(self, cmd, **k):
        class _R: returncode, stdout, stderr = 0, "", ""
        return _R()


def _run_with_watchdog(handles, probe, *, stall_timeout, fake_turns):
    saved = {"turns": trial_mod._run_agent_turns, "to": trial_mod.STALL_TIMEOUT_S,
             "ci": trial_mod.STALL_CHECK_INTERVAL_S}
    trial_mod.STALL_TIMEOUT_S = stall_timeout
    trial_mod.STALL_CHECK_INTERVAL_S = 0.05
    trial_mod._run_agent_turns = fake_turns
    backend = _Backend(handles)
    try:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            status, usage, _ = trial_mod.run_agent_phase(
                _Task(), _Agent(), backend, net=None, tdir=d, agent_logs=d / "logs",
                artifacts=d / "art", agent_timeout_s=1000, judge_on=False, resume_prompt="K",
                preempt_restart=True, progress_probe=probe)
        return backend, status, usage
    finally:
        trial_mod._run_agent_turns = saved["turns"]
        trial_mod.STALL_TIMEOUT_S = saved["to"]
        trial_mod.STALL_CHECK_INTERVAL_S = saved["ci"]


def test_stall_watchdog_restarts_wedged_agent():
    # Frozen log + a short stall timeout: the watchdog must stop() the wedged sandbox, which the
    # preemption-restart loop then recreates (re-seed). The first turn BLOCKS until that stop() lands.
    calls = [0]
    def fake_turns(backend, h, agent, task, *, budget, phase, **kw):
        calls[0] += 1
        if calls[0] == 1:
            h.stopped.wait(5)        # block like a hung torchrun until the watchdog stops us
            return (False, 1, 137)   # killed, not timed-out; sandbox_alive now False -> preemption
        return (True, 1, None)       # the restarted sandbox: time out -> end the run
    backend, status, usage = _run_with_watchdog(
        [_WedgeHandle(), _WedgeHandle()], probe=lambda: 1000, stall_timeout=0.3, fake_turns=fake_turns)
    assert [m for m, _ in backend.creates] == ["start", "start"], \
        f"watchdog stop() -> exactly one preemption-restart: {[m for m, _ in backend.creates]}"
    assert usage.get("preempt_restarts") == 1, usage
    print("ok: stall watchdog stop()s a frozen-log (wedged) sandbox -> preemption-restart recreates it")


def test_stall_watchdog_leaves_healthy_agent_alone():
    # A GROWING log means progress: the watchdog must NOT fire (no false-positive restart).
    size = [1000]
    def fake_turns(backend, h, agent, task, *, budget, phase, **kw):
        for _ in range(6):           # make progress for a bit, longer than the stall timeout
            size[0] += 500
            time.sleep(0.05)
        return (True, 1, None)       # then time out cleanly
    backend, status, usage = _run_with_watchdog(
        [_WedgeHandle()], probe=lambda: size[0], stall_timeout=0.2, fake_turns=fake_turns)
    assert [m for m, _ in backend.creates] == ["start"], \
        f"a growing log -> NO watchdog restart: {[m for m, _ in backend.creates]}"
    assert not usage.get("preempt_restarts"), usage
    print("ok: stall watchdog leaves a healthy (growing-log) agent alone — no false restart")


def test_turn_exception_on_gone_sandbox_is_treated_as_preemption():
    # h.resume()/snapshot() can raise "Sandbox not found" when the sandbox is reclaimed mid-turn
    # (preemption OUTSIDE h.wait()). With the sandbox GONE, that raise must become a restart, not a crash.
    calls = [0]
    def boom_turns(backend, h, agent, task, *, budget, phase, **kw):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("Modal Sandbox ta-xxx not found. This Sandbox has already shut down.")
        return (True, 1, None)   # the restarted sandbox times out -> ends the run
    h0 = _Handle((False, 1, 137, False), sandbox_alive=False)   # gone
    h1 = _Handle((True, 1, None, False), sandbox_alive=True)
    backend = _Backend([h0, h1])
    saved = trial_mod._run_agent_turns
    trial_mod._run_agent_turns = boom_turns
    try:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            status, usage, _ = trial_mod.run_agent_phase(
                _Task(), _Agent(), backend, net=None, tdir=d, agent_logs=d / "l", artifacts=d / "a",
                agent_timeout_s=1000, judge_on=False, resume_prompt="K",
                preempt_restart=True)
        assert [m for m, _ in backend.creates] == ["start", "start"], \
            f"resume-crash on a vanished sandbox -> preemption-restart: {[m for m, _ in backend.creates]}"
        assert usage.get("preempt_restarts") == 1, usage
    finally:
        trial_mod._run_agent_turns = saved
    print("ok: a turn exception on a vanished sandbox -> preemption-restart (not an agent-phase crash)")


def test_turn_exception_on_live_sandbox_reraises():
    # A raise while the sandbox is still ALIVE is a real bug — it must NOT be silently swallowed.
    def boom_turns(backend, h, agent, task, *, budget, phase, **kw):
        raise RuntimeError("unexpected real bug")
    h0 = _Handle((True, 1, 0, False), sandbox_alive=True)   # alive
    backend = _Backend([h0])
    saved = trial_mod._run_agent_turns
    trial_mod._run_agent_turns = boom_turns
    try:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            raised = False
            try:
                trial_mod.run_agent_phase(
                    _Task(), _Agent(), backend, net=None, tdir=d, agent_logs=d / "l", artifacts=d / "a",
                    agent_timeout_s=1000, judge_on=False, resume_prompt="K",
                    preempt_restart=True)
            except RuntimeError as e:
                raised = "unexpected real bug" in str(e)
            assert raised, "a turn exception on a LIVE sandbox must propagate (not be masked as preemption)"
            assert [m for m, _ in backend.creates] == ["start"], "no restart for a live-sandbox bug"
    finally:
        trial_mod._run_agent_turns = saved
    print("ok: a turn exception on a LIVE sandbox is re-raised (real bugs are not masked)")


# ----------------------------------------------- watchdog stop() vs a sandbox still shutting down

class _ShuttingDownHandle(_WedgeHandle):
    """Modal right after stop(): the sandbox still reads alive for a while as it shuts down."""
    def stop(self): self.stopped.set()


def test_watchdog_stop_then_shutting_down_raise_restarts_not_crashes():
    # A pilot run 2026-10-24: after the watchdog's stop() the sandbox still read alive, the resume
    # raised "Modal Sandbox is shutting down.", and that raise was re-raised as a bug on a live
    # sandbox -> the member was recorded `error` with no grade. It must be a preemption-restart.
    calls = [0]
    def fake_turns(backend, h, agent, task, *, budget, phase, **kw):
        calls[0] += 1
        if calls[0] == 1:
            h.stopped.wait(5)
            raise RuntimeError("Modal Sandbox is shutting down.")
        return (True, 1, None)
    backend, status, usage = _run_with_watchdog(
        [_ShuttingDownHandle(), _ShuttingDownHandle()], probe=lambda: 1000, stall_timeout=0.3,
        fake_turns=fake_turns)
    assert [m for m, _ in backend.creates] == ["start", "start"], [m for m, _ in backend.creates]
    assert usage.get("preempt_restarts") == 1, usage
    print("ok: a shutting-down raise after a watchdog stop() -> preemption-restart, not a crash")


def test_watchdog_stop_then_clean_exit_still_restarts():
    # The stopped turn can also come back as exit 0 (or a timeout) while the sandbox shuts down.
    # That is not a clean end of the agent phase: the sandbox is going away, so restart it.
    calls = [0]
    def fake_turns(backend, h, agent, task, *, budget, phase, **kw):
        calls[0] += 1
        if calls[0] == 1:
            h.stopped.wait(5)
            return (False, 1, 0)
        return (True, 1, None)
    backend, status, usage = _run_with_watchdog(
        [_ShuttingDownHandle(), _ShuttingDownHandle()], probe=lambda: 1000, stall_timeout=0.3,
        fake_turns=fake_turns)
    assert [m for m, _ in backend.creates] == ["start", "start"], [m for m, _ in backend.creates]
    assert usage.get("preempt_restarts") == 1, usage
    print("ok: a clean-looking exit after a watchdog stop() still restarts the sandbox")


def test_resume_into_harness_stopped_sandbox_ends_the_turns():
    # The real turn loop: turn 0 exits 0 just as the watchdog marks + stops the sandbox, which Modal
    # still reports alive. The resume raises; it must end the turns, not propagate.
    class H:
        exit_code = 0
        def wait(self, timeout_s):
            trial_mod._mark_harness_stopped(self)   # the watchdog lands during turn 0
            return False
        def exit_detail(self): return {"sandbox_alive": True}
        def resume(self, cmd): raise RuntimeError("Modal Sandbox is shutting down.")
    out = trial_mod._run_agent_turns(_Backend([]), H(), _Agent(), _Task(), budget=1000,
                                     phase=lambda m: None)
    assert out == (False, 1, 0), out
    print("ok: a resume into a harness-stopped sandbox ends the turns instead of raising")

