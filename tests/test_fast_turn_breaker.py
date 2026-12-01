"""The wedged-agent breaker: end an agent phase whose turns are all dying on arrival.

A carleson agent (2026-09-19) rehydrated a session larger than the model window, so every
`--continue` 400'd in ~11 s and the resume loop relaunched it 599 times in a row — ~21 h, zero work,
and a plausible-looking score row at the end. A turn shorter than the anti-hammer floor cannot have
done real work, so a run of them means wedged, not fast.
"""
import time

from agentteams import trial as T


class _Agent:
    def resume_command(self, task):
        return ["bash", "-lc", "claude -p --continue"]


class _Handle:
    """A sandbox whose turns take `turn_secs` and always exit cleanly."""
    def __init__(self, turn_secs):
        self.turn_secs, self.sandbox_alive, self.exit_code = turn_secs, True, 0
        self.resumes = 0
        self.n = 0

    def _secs(self):
        return self.turn_secs

    def wait(self, timeout):
        self.n += 1
        time.sleep(self._secs())
        return False                      # exited on its own; did not hit the deadline

    def resume(self, cmd):
        self.resumes += 1

    def cp_in(self, src, dst):
        pass


def _fast_loop(monkeypatch, *, min_turn, max_fast, turn_cap=20):
    monkeypatch.setattr(T, "RESUME_ENABLED", True)
    monkeypatch.setattr(T, "RESUME_MARGIN_S", 0)     # otherwise the 120 s margin ends the loop at once
    monkeypatch.setattr(T, "RESUME_MIN_TURN_S", min_turn)
    monkeypatch.setattr(T, "RESUME_MAX_FAST_TURNS", max_fast)
    # Bound the healthy cases by the TURN CAP rather than the clock, so "the breaker did not fire"
    # is a deterministic assertion instead of a race with wall time.
    monkeypatch.setattr(T, "RESUME_MAX_TURNS", turn_cap)
    monkeypatch.setattr(T, "_sandbox_alive", lambda h: True)


def _drive(h, budget=60):
    return T._run_agent_turns(
        backend=type("B", (), {"supports_resume": True})(), h=h, agent=_Agent(), task=None,
        budget=budget, phase=lambda *_a, **_k: None, resume_prompt_text="go",
    )


def test_a_run_of_instant_turns_ends_the_agent_phase(monkeypatch):
    _fast_loop(monkeypatch, min_turn=0.05, max_fast=5)
    h = _Handle(0.0)                                  # every turn dies on arrival
    timed_out, turns, _exit = _drive(h)
    # Turn 0 runs before the resume loop and is not timed, so the breaker counts RESUME turns:
    # 5 of them trips it, giving 6 total. Far short of the 20-turn cap it would otherwise run to.
    assert turns == 6, f"breaker should stop after 5 no-op resume turns, got {turns}"
    assert h.resumes == 5
    assert not timed_out                              # ended by the breaker, not the deadline


def test_real_turns_never_trip_the_breaker(monkeypatch):
    _fast_loop(monkeypatch, min_turn=0.01, max_fast=5)
    h = _Handle(0.02)                                 # each turn does real work
    _timed_out, turns, _exit = _drive(h)
    assert turns == 20, f"breaker fired on healthy turns after {turns} (expected the turn cap)"


def test_one_fast_turn_does_not_accumulate_toward_the_breaker(monkeypatch):
    _fast_loop(monkeypatch, min_turn=0.05, max_fast=3)

    class _Alternating(_Handle):
        def _secs(self):
            return 0.0 if self.n % 3 else 0.08        # a fast turn, then work: streak keeps resetting

    h = _Alternating(0.0)
    _timed_out, turns, _exit = _drive(h)
    assert turns == 20, f"an isolated fast turn should not trip the breaker (stopped at {turns})"


def test_breaker_default_is_generous_enough_for_real_agents():
    # exploit averaged ~57 s/turn and carleson's wedged turns ~11 s; the default must sit far above
    # any plausible run of genuinely quick turns, while still catching a wedge within minutes.
    assert T.RESUME_MAX_FAST_TURNS >= 15
    assert T.RESUME_MAX_FAST_TURNS * T.RESUME_MIN_TURN_S <= 900   # fires inside ~15 min
