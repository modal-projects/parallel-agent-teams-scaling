"""Regression tests for phase-1 exit-code capture (trial.py).

A turn-0 kill (codex SIGKILLed by the OOM-killer / a preemption) used to vanish into a bare
status="error" with no record of WHY — forcing a forensic dig through Modal logs. These tests pin
the capture: every trial records its agent exit code + a human reason on `usage` (so it reaches
results.jsonl), and any nonzero exit also drops a durable agent_crash.json with a log tail and
the sandbox-alive discriminator (process-level OOM vs whole-sandbox preemption).
"""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentteams import trial as T


def test_exit_reason():
    f = T._exit_reason
    assert f(0) == "clean exit (0)"
    assert "SIGKILL" in f(137) and "OOM" in f(137)            # the rep0/rep3 signature
    assert "SIGABRT" in f(134) and "heap OOM" in f(134)       # in-process / V8 OOM
    assert "SIGSEGV" in f(139)
    assert f(1) == "nonzero exit (1)"
    assert f(None, timed_out=True) == "timeout (killed at budget)"
    assert f(None) == "no exit code recorded"
    assert "OOMKilled" in f(137, oom=True)                    # local docker authoritative flag
    print("ok  _exit_reason classifies clean / SIGKILL / SIGABRT / timeout / oom-flag")


class _FakeHandle:
    """Minimal Handle: turn 0 exits with `code`, then the sandbox is queried for crash detail."""

    def __init__(self, code, *, sandbox_alive=True):
        self.exit_code = None
        self._code = code
        self._sandbox_alive = sandbox_alive

    def wait(self, _budget):           # one turn, no timeout; records the exit code like the real wait()
        self.exit_code = self._code
        return False

    def logs(self):
        return "".join(f"line {i}\n" for i in range(60))

    def oom_killed(self):
        return False                    # Modal-like: no authoritative flag — read the exit code instead

    def exit_detail(self):
        return {"exit_code": self._code, "sandbox_alive": self._sandbox_alive}

    def export(self, _paths, _dest):
        return {}

    def stop(self):
        pass


class _FakeBackend:
    backend_name = "fake"
    supports_resume = False             # keep it to a single turn — exercises the turn-0 path

    def __init__(self, handle):
        self._handle = handle

    def build(self, *a, **k):
        pass

    def start(self, *a, **k):
        return self._handle


class _FakeAgent:
    name = "codex-gpt-5.5"
    uses_judge = False

    def command(self, _task):
        return ["run"]

    def resume_command(self, _task):
        return ["resume"]

    def secrets(self):
        return {}

    def extra_mounts(self, _task):
        return []

    def spec(self):
        return {"cli": "codex", "model": "gpt-5.5"}


@pytest.fixture(autouse=True)
def _no_time_budget_line(monkeypatch):
    monkeypatch.setattr(T, "TIME_BUDGET_PROMPT", False)


def _run(code, *, sandbox_alive=True):
    tmp = Path(tempfile.mkdtemp())
    task = SimpleNamespace(
        id="kernelbench/kda-chunk-forward", agent_env={}, instruction="do the thing",
        workspace=[], agent_timeout_s=10, artifact="/app/best/solution.py", resources={}, root=tmp,
    )
    h = _FakeHandle(code, sandbox_alive=sandbox_alive)
    status, usage, _crossed = T.run_agent_phase(
        task, _FakeAgent(), _FakeBackend(h), net=None,
        tdir=tmp, agent_logs=tmp / "logs", artifacts=tmp / "artifacts",
        agent_timeout_s=10, judge_on=False,
    )
    return status, usage, tmp


def test_turn0_crash():
    status, usage, tdir = _run(137)
    assert status == "error", status
    assert usage["agent_exit_code"] == 137, usage.get("agent_exit_code")
    assert usage["agent_turns"] == 1, usage.get("agent_turns")
    assert "SIGKILL" in usage["agent_exit_reason"], usage["agent_exit_reason"]
    assert "process-level OOM-kill" in usage["agent_exit_reason"], usage["agent_exit_reason"]
    crash = json.loads((tdir / "agent_crash.json").read_text())
    assert crash["exit_code"] == 137 and crash["status"] == "error"
    assert crash["exit_detail"]["sandbox_alive"] is True
    assert crash["log_tail"].strip().endswith("line 59")   # tail captured
    print("ok  turn-0 SIGKILL -> status=error, exit code + reason on usage, agent_crash.json written")


def test_preemption_marker():
    _status, usage, _tdir = _run(137, sandbox_alive=False)
    assert "preemption/infra" in usage["agent_exit_reason"], usage["agent_exit_reason"]
    print("ok  dead sandbox -> reason flags preemption/infra (not process-level OOM)")


def test_clean_exit_no_crash_file():
    status, usage, tdir = _run(0)
    assert status == "success", status
    assert usage["agent_exit_code"] == 0
    assert usage["agent_exit_reason"] == "clean exit (0)"
    assert not (tdir / "agent_crash.json").exists(), "no crash file on a clean exit"
    print("ok  clean exit -> status=success, exit code recorded, no agent_crash.json")

