"""Regression tests for the optional `variant:` knob (experiment.py + cli id wiring).

`variant: <slug>` appends `-<slug>` to the *recorded* task_id so a run records its own arm while still
executing the real task dir (no duplicate task). The invariant that matters: the recorded task_id and
trial id are variant-aware AND consistent with the resume-match key (`runner._spec_trial_id`), while a run
with NO variant keeps byte-identical ids to before (so resuming an existing run dir still skips its
finished trials).
"""

import os
import tempfile

import yaml

from agentteams import runner
from agentteams.experiment import load_experiment
from agentteams.stores import layout

TASK = "kernelbench/kda-chunk-forward"


def _load(doc: dict):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.safe_dump(doc, f)
        p = f.name
    try:
        return load_experiment(p)
    finally:
        os.unlink(p)


def test_variant_suffixes_recorded_id_and_trial_id():
    exp = _load({"name": "x", "tasks": [TASK],
                 "agent": {"cli": "codex", "model": "gpt-5.5", "version": "latest"},
                 "variant": "websearch", "repeat": 2})
    rec = {runner._spec_record_task_id(s) for s in exp.specs}
    assert rec == {f"{TASK}-websearch"}, rec
    tids = {runner._spec_trial_id(s) for s in exp.specs}
    assert tids == {
        "kernelbench__kda-chunk-forward-websearch__codex-gpt-5.5_latest__rep0",
        "kernelbench__kda-chunk-forward-websearch__codex-gpt-5.5_latest__rep1",
    }, tids
    print("ok: variant suffixes the recorded task_id and bakes into a unique trial id per replica")


def test_no_variant_is_byte_identical_to_before():
    # The resume-safety guarantee: omitting `variant:` must not change any id, so an in-flight run dir
    # (whose finished trials are keyed by these ids) still resumes correctly.
    exp = _load({"name": "x", "tasks": [TASK],
                 "agent": {"cli": "codex", "model": "gpt-5.5", "version": "latest"}, "repeat": 2})
    for s in exp.specs:
        assert s.task_variant is None
        assert runner._spec_record_task_id(s) == TASK
    assert {runner._spec_trial_id(s) for s in exp.specs} == {
        "kernelbench__kda-chunk-forward__codex-gpt-5.5_latest__rep0",
        "kernelbench__kda-chunk-forward__codex-gpt-5.5_latest__rep1",
    }
    print("ok: no variant -> ids unchanged (resume-safe)")


def test_trial_id_matches_layout_from_recorded_id():
    # _run_one persists Trial.id = paths.trial_id built from the recorded id; the resume key
    # (_spec_trial_id) must equal layout.trial_id(recorded_id, agent, repN) or resume would re-run.
    exp = _load({"name": "x", "tasks": [TASK],
                 "agent": {"cli": "codex", "model": "gpt-5.5", "version": "latest"},
                 "variant": "websearch", "repeat": 3})
    for s in exp.specs:
        expected = layout.trial_id(runner._spec_record_task_id(s), s.agent.name, f"rep{s.replica}")
        assert runner._spec_trial_id(s) == expected, (runner._spec_trial_id(s), expected)
    print("ok: resume-match key equals layout.trial_id(recorded_id, agent, repN)")


def test_variant_is_kept_for_teams():
    exp = _load({"name": "x", "tasks": [TASK], "agent": {"cli": "codex"}, "variant": "forum10",
                 "team": {"size": 10, "channel": "forum"}})
    assert exp.team is not None and exp.team.size == 10
    assert runner._spec_record_task_id(exp.specs[0]) == f"{TASK}-forum10"
    print("ok: variant is honored with a team (its own recorded task id), not rejected")


def test_bad_variant_slug_raises():
    for bad in ["web search", "a/b", "v@2"]:
        try:
            _load({"name": "x", "tasks": [TASK],
                   "agent": {"cli": "codex"}, "variant": bad})
        except ValueError as e:
            assert "variant" in str(e)
            continue
        raise AssertionError(f"expected ValueError for variant={bad!r}")
    print("ok: non-slug variant values are rejected")


def test_per_task_variant_override():
    exp = _load({"name": "x", "tasks": [TASK], "agent": {"cli": "codex"},
                 "variant": "base", "task_overrides": {TASK: {"variant": "special"}}})
    assert runner._spec_record_task_id(exp.specs[0]) == f"{TASK}-special"
    print("ok: task_overrides[...].variant overrides the run-level default")

