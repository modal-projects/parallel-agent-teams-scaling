"""A stalled Volume upload holds up only its own file (stores/modal_volume.py).

Regression for 2026-11-01: Modal's blob upload has no timeout, and the run store held ONE run-wide lock
across every upload. A stalled heartbeat upload kept that lock for 1-2 h, and every other write of the
run (a member's channel mirror, its results row) waited behind it.

And a stalled upload never holds up the run's final heartbeat (2026-11-02).
"""
import json
import threading
import time

import pytest


class _Batch:
    def __init__(self, vol):
        self.vol, self.puts = vol, []

    def put_file(self, src, remote):
        self.puts.append((remote, src.getvalue() if hasattr(src, "getvalue") else src.read_bytes()))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for remote, data in self.puts:
            gate = self.vol.gates.pop(remote, None)
            if gate is not None:
                gate.wait(10)   # this upload stalls until the test releases it
            if remote in self.vol.broken:
                raise OSError(f"upload of {remote} failed")
            self.vol.files[remote] = data
            self.vol.landed.append((remote, data))
        return False


class FakeVolume:
    def __init__(self):
        self.files, self.gates, self.broken, self.landed = {}, {}, set(), []

    def batch_upload(self, force=False):
        return _Batch(self)


def _wait(cond, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not cond() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert cond()


def _store(monkeypatch, tmp_path):
    modal = pytest.importorskip("modal")
    vol = FakeVolume()
    monkeypatch.setattr(modal.Volume, "from_name", lambda *a, **k: vol)
    from agentteams.stores.modal_volume import ModalRunStore
    return ModalRunStore("r", group="g", staging_root=tmp_path, environment_name="env"), vol


def test_a_stalled_upload_holds_up_only_its_own_file(monkeypatch, tmp_path):
    store, vol = _store(monkeypatch, tmp_path)
    hb = f"/{store.run_id}/heartbeat.json"
    stall = vol.gates[hb] = threading.Event()
    first = threading.Thread(target=store.write_text, args=("heartbeat.json", "beat 1"), daemon=True)
    first.start()
    time.sleep(0.2)   # the heartbeat upload is now stalled inside its lock

    mirrored = threading.Event()
    threading.Thread(target=lambda: (store.write_text("bus/x/forum/posts.jsonl", "rows"), mirrored.set()),
                     daemon=True).start()
    assert mirrored.wait(2), "a write to another file waited on the stalled heartbeat upload"
    assert vol.files[f"/{store.run_id}/bus/x/forum/posts.jsonl"] == b"rows"

    # The same file stays in order: the next beat waits for the stalled one, then lands last.
    second = threading.Thread(target=store.write_text, args=("heartbeat.json", "beat 2"), daemon=True)
    second.start()
    second.join(0.3)
    assert second.is_alive(), "a second write to the stalled file must wait for the first"
    stall.set()
    first.join(2)
    second.join(2)
    assert vol.files[hb] == b"beat 2"


def test_a_stalled_heartbeat_upload_does_not_hold_up_the_final_heartbeat(monkeypatch, tmp_path):
    """2026-11-02: the heartbeat thread's upload of heartbeat.json hung for 19 h. _Heartbeat.stop() then
    waited on that file's lock to stamp "finished" until Modal's 24 h function timeout, and everything
    waiting on the run's terminal heartbeat (e.g. a script that parks the model server) waited with it."""
    from agentteams import runner

    store, vol = _store(monkeypatch, tmp_path)
    monkeypatch.setattr(type(store), "UPLOAD_TIMEOUT_S", 0.2)
    monkeypatch.setattr(runner.Heartbeat, "INTERVAL_S", 0.05)
    hb = f"/{store.run_id}/heartbeat.json"

    def beats():
        return [json.loads(data)["status"] for remote, data in vol.landed if remote == hb]

    beat = runner.Heartbeat(store, None, total=1).start()
    stall = vol.gates[hb] = threading.Event()
    _wait(lambda: hb not in vol.gates)   # the thread's next beat is now stalled in its upload

    t0 = time.monotonic()
    beat.stop("finished")
    assert time.monotonic() - t0 < 2, "stop() waited on the stalled heartbeat upload"
    assert beats()[-1] == "finished"

    # The stalled "running" beat lands late, on top of "finished"; the store puts the newest back.
    stall.set()
    _wait(lambda: not any(t.name.startswith("upload ") for t in threading.enumerate()))
    assert beats()[-3:] == ["finished", "running", "finished"]


def test_a_failed_upload_still_raises_in_the_writer(monkeypatch, tmp_path):
    store, vol = _store(monkeypatch, tmp_path)
    vol.broken.add(f"/{store.run_id}/results.jsonl")
    with pytest.raises(OSError, match="results.jsonl"):
        store.write_text("results.jsonl", "")
