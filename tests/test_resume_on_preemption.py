"""Regression tests for preemption-safe run resume (runner.init_run_store / RunStore.resume).

A detached runner can be preempted by Modal, which restarts the Function on the SAME input
(modal.com/docs/guide/preemption). The restart re-ran runner.run_spec from scratch; because the run dir
already had data it auto-suffixed a fresh dir (run -> run_b -> run_c …) and re-launched every GPU
trial — proliferating run dirs and orphaning GPU sandboxes. The fix: cli detects "this runner
call already created a dir" (matching the stable modal_call_id stamped in config.json) and resumes
it, skipping trials that already finished.
"""

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from agentteams import runner
from agentteams.stores import LocalRunStore, layout


@contextmanager
def _results_dir(path: Path):
    """Point the local store at a temp dir (runner.make_run_store reads RESULTS_DIR)."""
    prev = os.environ.get("RESULTS_DIR")
    os.environ["RESULTS_DIR"] = str(path)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("RESULTS_DIR", None)
        else:
            os.environ["RESULTS_DIR"] = prev


CALL_ID = "fc-TESTCALL000000000000000000"


def _row(trial_id: str, status: str = "success") -> str:
    return json.dumps({"id": trial_id, "task_id": "t/x", "status": status,
                       "reward": 0.0, "score": 1.0}) + "\n"


def _seed_run(results_dir: Path, run_name: str, group: str, call_id, finished_ids):
    """Create a run dir on disk as a first runner attempt would: config.json carrying the
    runner call id + a results.jsonl with one row per already-finished trial."""
    store = LocalRunStore.from_results_dir(results_dir, run_name, group)
    config = {"run_name": run_name, "runner": {"modal_call_id": call_id}}
    store.init_run(config)
    store.write_text(layout.RESULTS_FILE, "".join(_row(t) for t in finished_ids))
    return store


def test_finished_trial_ids():
    text = _row("a") + "\n" + "  \n" + "not json\n" + _row("b", "error")
    assert layout.finished_trial_ids(text) == {"a", "b"}
    assert layout.finished_trial_ids(None) == set()
    print("ok: finished_trial_ids parses rows, tolerates blanks/garbage")


def test_local_resume_returns_finished_ids():
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        store = _seed_run(rd, "run", "g", CALL_ID, ["t1", "t2"])
        assert store.resume() == {"t1", "t2"}
    print("ok: LocalRunStore.resume returns finished ids")


def test_resume_detected_for_same_call_id():
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        with _results_dir(rd):
            _seed_run(rd, "run", "g", CALL_ID, ["t1"])
            # Same runner call_id in config => preemption restart => must resume, not init.
            config = {"run_name": "run", "runner": {"modal_call_id": CALL_ID}}
            store, resumed = runner.init_run_store("local", "run", "g", config, if_exists="suffix")
            assert resumed is True, "should detect resume for matching call id"
            assert store.run_id.endswith("run"), f"should reuse the base dir, got {store.run_id}"
            # The seeded row survived (resume must not wipe the dir).
            assert layout.finished_trial_ids(store.read_text(layout.RESULTS_FILE)) == {"t1"}
    print("ok: resume detected + dir preserved for matching call id")


def test_resume_under_if_exists_replace_does_not_wipe():
    # A past failure mode: if_exists=replace + a preemption restart wiped the dir each time. Resume
    # must win over replace so finished trials are not lost.
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        with _results_dir(rd):
            _seed_run(rd, "run", "g", CALL_ID, ["t1"])
            config = {"run_name": "run", "runner": {"modal_call_id": CALL_ID}}
            store, resumed = runner.init_run_store("local", "run", "g", config, if_exists="replace",
                                                 replace_task_ids={"t/x"})
            assert resumed is True
            assert layout.finished_trial_ids(store.read_text(layout.RESULTS_FILE)) == {"t1"}
    print("ok: resume beats if_exists=replace (no data loss on restart)")


def test_resume_finds_my_suffixed_dir_past_unrelated_base():
    # The real layout: an OLD completed run owns the base dir, so my first attempt suffixed to _b
    # (carrying my call id). On a preemption restart the scan must skip the unrelated base and
    # resume MY _b — not suffix to _c.
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        with _results_dir(rd):
            _seed_run(rd, "run", "g", "fc-OLDRUN", ["old0"])          # base: someone else's run
            _seed_run(rd, "run_b", "g", CALL_ID, ["t1", "t2"])        # _b: my first attempt
            config = {"run_name": "run", "runner": {"modal_call_id": CALL_ID}}
            store, resumed = runner.init_run_store("local", "run", "g", config, if_exists="suffix")
            assert resumed is True
            assert store.run_id.endswith("run_b"), f"should resume _b, got {store.run_id}"
            assert layout.finished_trial_ids(store.read_text(layout.RESULTS_FILE)) == {"t1", "t2"}
    print("ok: resume finds my suffixed dir past an unrelated base")


def test_no_resume_for_different_call_id_suffixes():
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        with _results_dir(rd):
            _seed_run(rd, "run", "g", "fc-OTHERCALL", ["t1"])
            # A genuinely new launch (different call id) must NOT resume the other call's dir; it
            # auto-suffixes to a fresh one and starts empty.
            config = {"run_name": "run", "runner": {"modal_call_id": CALL_ID}}
            store, resumed = runner.init_run_store("local", "run", "g", config, if_exists="suffix")
            assert resumed is False
            assert store.run_id.endswith("run_b"), f"expected suffix dir, got {store.run_id}"
    print("ok: different call id auto-suffixes (no cross-run resume)")


def test_no_resume_when_call_id_missing():
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        with _results_dir(rd):
            _seed_run(rd, "run", "g", CALL_ID, ["t1"])
            config = {"run_name": "run", "runner": {"modal_call_id": None}}  # local, no fc
            store, resumed = runner.init_run_store("local", "run", "g", config, if_exists="suffix")
            assert resumed is False
            assert store.run_id.endswith("run_b")
    print("ok: missing call id never resumes (local runs unaffected)")



def test_resume_recognises_a_run_started_before_the_runner_rename():
    """config.json files written before the key was renamed name the runner `orchestrator`. A run started
    then must still resume when Modal restarts its runner, or every agent would launch a second time."""
    with tempfile.TemporaryDirectory() as d:
        rd = Path(d)
        with _results_dir(rd):
            store = LocalRunStore.from_results_dir(rd, "run", "g")
            store.init_run({"run_name": "run", "orchestrator": {"modal_call_id": CALL_ID}})
            store.write_text(layout.RESULTS_FILE, _row("t1"))
            config = {"run_name": "run", "runner": {"modal_call_id": CALL_ID}}
            resumed_store, resumed = runner.init_run_store("local", "run", "g", config, if_exists="suffix")
            assert resumed is True and resumed_store.run_id == store.run_id
