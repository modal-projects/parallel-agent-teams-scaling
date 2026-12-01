"""Every task under tasks/ loads, and its benchmark has an entry in sources.SOURCES.

A task is `tasks/<benchmark>/<task>/` with a task.toml; directories without one (kernelbench/_shared,
kernelbench/_swinmlp) are build inputs, not tasks. Every experiment spec under experiments/ must name
only tasks that exist, or tasks that a benchmark's fetch.py downloads (tasks/mlsbench: its files.sha256 lists
their files).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentteams.experiment import load_experiment
from agentteams.sources import SOURCES
from agentteams.task import load_task

ROOT = Path(__file__).resolve().parents[1]
TASK_DIRS = sorted(p.parent for p in (ROOT / "tasks").glob("*/*/task.toml"))
DOWNLOADED = sorted({m.parent / line.split(" ", 2)[2].split("/")[0]
                     for m in (ROOT / "tasks").glob("*/files.sha256") for line in m.read_text().splitlines()})
SPECS = sorted((ROOT / "experiments").glob("**/*.yaml"))


def test_the_task_tree_is_not_empty():
    benchmarks = {p.parent.name for p in [*TASK_DIRS, *DOWNLOADED]}
    assert benchmarks == set(SOURCES), "every benchmark has a task (stored here or downloaded), and only known ones"


@pytest.mark.parametrize("task_dir", TASK_DIRS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_task_loads_and_its_benchmark_is_registered(task_dir):
    benchmark = task_dir.parent.name
    assert benchmark in SOURCES, f"{benchmark!r} has no entry in agentteams.sources.SOURCES"
    task = load_task(task_dir)
    assert task.id == f"{benchmark}/{task_dir.name}" and task.source == benchmark
    assert task.instruction.strip(), "instruction.md is empty"
    assert task.artifact.startswith("/"), task.artifact
    assert (task.tests_dir / "test.sh").is_file(), "the grader is tests/test.sh"
    assert (task.environment / "Dockerfile").is_file()
    assert task.agent_timeout_s > 0 and task.verifier_timeout_s > 0
    assert task.verifier is not None, "every task is graded in a verifier"
    if task.verifier.image_context is not None:
        assert (Path(task.verifier.image_context) / (task.verifier.dockerfile or "Dockerfile")).is_file()


@pytest.mark.parametrize("path", SPECS, ids=lambda p: str(p.relative_to(ROOT / "experiments")))
def test_experiment_spec_names_only_existing_tasks(path, monkeypatch):
    for var in ("QWEN_BASE_URL", "DEEPSEEK_BASE_URL"):
        monkeypatch.setenv(var, "https://model.example")
    monkeypatch.delenv("AGENTTEAMS_BASE_URL", raising=False)
    exp = load_experiment(path, tasks_dir=ROOT / "tasks")
    assert exp.specs
    for spec in exp.specs:
        assert spec.task_dir.resolve() in [*TASK_DIRS, *DOWNLOADED], f"{path.name}: no task at {spec.task_dir}"
