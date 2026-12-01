"""Tests for runner.Heartbeat terminal-status stamping (the runaway-heartbeat fix).

2026-08-28 incident: team runs died at startup (a SystemExit from a startup check) AFTER
_Heartbeat.start(), and nothing stopped the daemon thread — it kept stamping status="running" inside
the finished-input Modal container for >20h, faking liveness to `agentteams runs` and recreating the
run dir (heartbeat.json only) after the dir was deleted. _Heartbeat is a context manager whose __exit__
stamps a terminal status on EVERY exit — "finished" on a clean one, "error" + the exception message on
any BaseException (SystemExit included), or the exception's own `heartbeat_status`
(team.TeamNeedsRecovery -> "needs_recovery").
"""

import json
import shutil
import threading
import time
from pathlib import Path

import pytest

from agentteams import runner
from agentteams.stores import layout
from agentteams.team import TeamNeedsRecovery


@pytest.fixture(autouse=True)
def _fast_beats(monkeypatch):
    # fast beats so the "no beat after exit" waits stay short
    monkeypatch.setattr(runner.Heartbeat, "INTERVAL_S", 0.05)


class FakeStore:
    """The only RunStore surface _Heartbeat touches: write_text."""

    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def write_text(self, rel: str, text: str) -> None:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def _hb_threads():
    return [t for t in threading.enumerate() if t.name == "heartbeat"]


def _read(root: Path):
    p = root / layout.HEARTBEAT_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


CONFIG = {"runner": {"host": "h", "pid": 1, "modal_call_id": "fc-test"}}


def test_clean_exit_stamps_finished(tmp_path: Path):
    store = FakeStore(tmp_path / "clean")
    with runner.Heartbeat(store, CONFIG, total=2) as hb:
        assert _read(store.root)["status"] == "running", "start() should stamp running immediately"
        hb.tick()
        hb.tick()
    assert not _hb_threads(), "thread must be joined on exit"
    hb_json = _read(store.root)
    assert hb_json["status"] == "finished"
    assert hb_json["trials_done"] == 2 and hb_json["trials_total"] == 2
    assert hb_json["runner"]["modal_call_id"] == "fc-test"
    assert "error" not in hb_json, "schema unchanged on the happy path"


def test_exception_stamps_error_and_stops(tmp_path: Path):
    store = FakeStore(tmp_path / "err")
    raised = False
    try:
        with runner.Heartbeat(store, CONFIG, total=None):
            raise SystemExit("got source='mlsbench'")  # the incident class: BaseException, not Exception
    except SystemExit:
        raised = True
    assert raised, "__exit__ must not swallow the exception"
    assert not _hb_threads(), "thread must be joined even when the body raises"
    hb_json = _read(store.root)
    assert hb_json["status"] == "error"
    assert "mlsbench" in hb_json["error"]
    assert hb_json["runner"]["modal_call_id"] == "fc-test"

    # No further beats, and no resurrecting a deleted run dir.
    shutil.rmtree(store.root)
    time.sleep(max(0.2, runner.Heartbeat.INTERVAL_S * 4))
    assert _read(store.root) is None, "a dead run must not recreate its dir"


def test_refused_team_restart_stamps_needs_recovery(tmp_path: Path):
    # A scheduler relaunches an `error` run; a refused restart must not read as one.
    store = FakeStore(tmp_path / "refused")
    with pytest.raises(TeamNeedsRecovery):
        with runner.Heartbeat(store, CONFIG, total=3):
            raise TeamNeedsRecovery("NEEDS MANUAL RECOVERY: ...")
    hb_json = _read(store.root)
    assert hb_json["status"] == "needs_recovery" and "TeamNeedsRecovery" in hb_json["error"], hb_json
