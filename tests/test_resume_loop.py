"""The auto-resume loop every agent runs (trial._run_agent_turns), with fake handles.

An agent CLI does one turn and exits, often long before its budget, so the harness re-runs it in place
until the budget is spent. Covers: plain resume (no prompt rewrite, the turn cap), the run-level margin,
a backend without resume, in-place OOM recovery with the OOM nudge, no in-place resume after a
preemption, and the cap on consecutive killed turns.
"""

from pathlib import Path

import pytest

from agentteams import trial as trial_mod
from agentteams.trial import _run_agent_turns


@pytest.fixture(autouse=True)
def _no_anti_hammer_sleep(monkeypatch):
    monkeypatch.setattr(trial_mod, "RESUME_MIN_TURN_S", 0)   # don't sleep between fast fake turns


class _FakeHandle:
    """Records resume cmds + cp_in'd file CONTENTS; exits cleanly each turn until `exits` runs out."""
    def __init__(self, exits: int):
        self._exits = exits          # number of clean turn exits before we report a timeout
        self.exit_code = 0
        self.resumes = 0
        self.cp_ins: list[tuple[str, str]] = []   # (container_path, content)

    def wait(self, timeout_s):
        if self._exits > 0:
            self._exits -= 1
            self.exit_code = 0
            return False             # exited cleanly
        self.exit_code = None
        return True                  # timed out -> ends the loop

    def resume(self, cmd):
        self.resumes += 1

    def cp_in(self, host, container):
        self.cp_ins.append((container, Path(host).read_text(encoding="utf-8")))
        return True


class _FakeBackend:
    def __init__(self, supports_resume=True):
        self.supports_resume = supports_resume


class _FakeAgent:
    def resume_command(self, task):
        return ["echo", "resume"]

    def spec(self):
        return {"cli": "codex", "model": "gpt-5.5"}


def test_resume_loop_resumes_without_rewriting_the_prompt():
    h = _FakeHandle(exits=2)
    timed_out, turns, last_exit = _run_agent_turns(
        _FakeBackend(), h, _FakeAgent(), task=None, budget=100_000, phase=lambda _m: None,
    )
    assert h.cp_ins == [], "a clean turn never rewrites the resume prompt"
    assert turns >= 2 and h.resumes >= 1


def test_resume_loop_honors_max_turns():
    h = _FakeHandle(exits=10)
    timed_out, turns, _ = _run_agent_turns(
        _FakeBackend(), h, _FakeAgent(), task=None, budget=100_000, phase=lambda _m: None, max_turns=4,
    )
    assert turns == 4 and h.resumes == 3 and not timed_out, f"loop stopped at the max_turns cap, got {turns}"


def test_resume_margin_ends_the_loop_near_the_deadline():
    # 60 s of budget is inside RESUME_MARGIN_S (120 s): a clean turn-0 exit is not resumed.
    h = _FakeHandle(exits=5)
    _, turns, _ = _run_agent_turns(
        _FakeBackend(), h, _FakeAgent(), task=None, budget=60, phase=lambda _m: None, max_turns=3,
    )
    assert h.resumes == 0 and turns == 1, f"resumes={h.resumes} turns={turns}"


def test_resume_loop_skips_when_no_resume_support():
    h = _FakeHandle(exits=5)
    timed_out, turns, last_exit = _run_agent_turns(
        _FakeBackend(supports_resume=False), h, _FakeAgent(), task=None, budget=100_000,
        phase=lambda _m: None,
    )
    assert turns == 1 and h.resumes == 0 and h.cp_ins == [], "no resume support -> single turn (docker backend)"


class _KillHandle:
    """Fake handle that exits each turn with a scripted code; exit_detail reports sandbox_alive
    (True = process killed in place / OOM; False = whole sandbox gone / preemption)."""
    def __init__(self, exit_codes, sandbox_alive=True):
        self._codes = list(exit_codes)
        self._i = 0
        self.exit_code = None
        self.sandbox_alive = sandbox_alive
        self.resumes = 0
        self.cp_ins = []

    def wait(self, timeout_s):
        if self._i < len(self._codes):
            self.exit_code = self._codes[self._i]
            self._i += 1
            return False
        self.exit_code = None
        return True

    def exit_detail(self):
        return {"exit_code": self.exit_code, "sandbox_alive": self.sandbox_alive}

    def resume(self, cmd):
        self.resumes += 1

    def cp_in(self, host, container):
        self.cp_ins.append((container, Path(host).read_text(encoding="utf-8")))
        return True


def test_resume_recovers_from_oom_in_place():
    h = _KillHandle(exit_codes=[137, 0, 0], sandbox_alive=True)   # turn-0 OOM, then clean turns
    timed_out, turns, last_exit = _run_agent_turns(
        _FakeBackend(), h, _FakeAgent(), task=None, budget=100_000, phase=lambda _m: None,
        resume_prompt_text="KEEP-GOING",
    )
    assert turns > 1 and h.resumes >= 1, f"a turn-0 OOM (sandbox alive) is recovered, not abandoned: turns={turns}"
    assert h.cp_ins and h.cp_ins[0][0] == "/app/.resume_prompt.md", \
        "resuming after a kill rewrites the prompt (to prepend the OOM note)"
    note_text = h.cp_ins[0][1]
    assert "terminated mid-execution" in note_text and "KEEP-GOING" in note_text, \
        "the resume-after-kill prompt = OOM note + the base keep-going prompt"
    assert len(h.cp_ins) == 1, "a clean turn after the recovery does not rewrite the prompt again"


def test_no_resume_after_preemption():
    h = _KillHandle(exit_codes=[137], sandbox_alive=False)   # whole sandbox gone — /app lost
    timed_out, turns, last_exit = _run_agent_turns(
        _FakeBackend(), h, _FakeAgent(), task=None, budget=100_000, phase=lambda _m: None,
        resume_prompt_text="KEEP-GOING",
    )
    assert turns == 1 and h.resumes == 0, "a whole-sandbox loss (preemption) is NOT resumed in-place"
    assert last_exit == 137, "run_agent_phase's restart path sees the kill"


def test_resume_crash_cap_bounds_oom_loop(monkeypatch):
    monkeypatch.setattr(trial_mod, "RESUME_MAX_CRASHES", 3)
    h = _KillHandle(exit_codes=[137] * 10, sandbox_alive=True)   # OOMs every single turn
    _run_agent_turns(
        _FakeBackend(), h, _FakeAgent(), task=None, budget=100_000, phase=lambda _m: None,
        resume_prompt_text="KEEP-GOING",
    )
    assert h.resumes == trial_mod.RESUME_MAX_CRASHES - 1, \
        f"a config that OOMs every turn stops after the crash cap, not the full budget: resumes={h.resumes}"
