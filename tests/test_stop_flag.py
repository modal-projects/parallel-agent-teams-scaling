"""The harness STOP flag: a STOP file at the run root ends the agent phase as if the deadline were now.

Covers the store predicate (LocalRunStore.stop_requested), _run_agent_turns honoring a set stop_event
(timed_out=True, no resume), the phase-1 poller wiring (parallel agents and team members), and the
sandbox identity tags that let one run's sandboxes be found and stopped.
"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path

from agentteams import team, trial
from agentteams.backends.base import ModalVolumeMount
from agentteams.backends.modal import ModalBackend
from agentteams.stores import layout
from agentteams.stores.local import LocalRunStore


def test_local_store_stop_requested_follows_the_flag_file():
    with tempfile.TemporaryDirectory() as d:
        store = LocalRunStore(Path(d))
        assert store.stop_requested() is False
        store.write_text(layout.STOP_FILE, "{}")
        assert store.stop_requested() is True


class _Handle:
    """A sandbox handle whose turn ends with exit 137 (killed in place) and that is 'alive' — the
    combination _run_agent_turns would normally RESUME."""

    def __init__(self):
        self.exit_code = None
        self.resumes = 0

    def wait(self, budget):
        self.exit_code = 137
        return False  # not a timeout

    def resume(self, cmd):
        self.resumes += 1

    def exec(self, *a, **k):
        class R:
            exit_code, stdout, stderr = 0, "", ""
        return R()


class _Backend:
    supports_resume = True


class _Agent:
    def resume_command(self, task):
        return ["claude", "-p", "go"]


def test_run_agent_turns_ends_without_resume_when_stop_event_is_set(monkeypatch):
    monkeypatch.setattr(trial, "_sandbox_alive", lambda h: True)
    h = _Handle()
    ev = threading.Event()
    ev.set()
    timed_out, turns, last_exit = trial._run_agent_turns(
        _Backend(), h, _Agent(), task=None, budget=3600, phase=lambda m: None, stop_event=ev)
    assert timed_out is True and turns == 1 and last_exit == 137
    assert h.resumes == 0, "a STOPped phase must not resume the agent"


def test_run_agent_turns_resumes_normally_without_stop(monkeypatch):
    # sanity: the same handle WITHOUT the flag would resume (bounded by RESUME_MAX_CRASHES)
    monkeypatch.setattr(trial, "_sandbox_alive", lambda h: True)
    monkeypatch.setattr(trial, "RESUME_MIN_TURN_S", 0)
    h = _Handle()
    timed_out, turns, _ = trial._run_agent_turns(
        _Backend(), h, _Agent(), task=None, budget=3600, phase=lambda m: None, stop_event=threading.Event())
    assert timed_out is False and turns > 1 and h.resumes >= 1


def test_phase1_and_team_thread_the_store_predicate():
    import inspect
    assert "stop_requested" in inspect.signature(trial.run_agent_phase).parameters
    src = inspect.getsource(trial.run_trial)
    assert 'stop_requested=getattr(run_store, "stop_requested", None)' in src
    tsrc = inspect.getsource(team.run_team)
    assert 'stop_requested=getattr(run_store, "stop_requested", None)' in tsrc


def test_sandbox_tags_derive_from_the_trial_volume_mount():
    m = ModalVolumeMount(volume_name="v", sub_path="paper/qwen38_parallel__claude-Qwen-Qwen3.8-27B/"
                         "edgebench__carleson-formalization__claude-Qwen_Qwen3.8-27B__rep3/agent_logs",
                         container_path="/logs")
    tags = ModalBackend._sandbox_tags([m])
    assert tags["role"] == "agent"
    assert tags["run"] == "qwen38_parallel__claude-Qwen-Qwen3.8-27B"
    assert tags["trial"].startswith("edgebench__carleson-formalization__claude") and len(tags["trial"]) <= 63
    v = ModalVolumeMount(volume_name="v", sub_path="g/run/trial/verifier_logs", container_path="/logs/verifier")
    assert ModalBackend._sandbox_tags([v])["role"] == "verifier"
    assert ModalBackend._sandbox_tags([("host", "/container", True)]) == {}
