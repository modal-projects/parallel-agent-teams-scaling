"""tasks/mlsbench/fetch.py: the two MLS-Bench tasks are downloaded, not stored in the repository.

These tests run offline. They cover the changes the script makes to MLS-Bench's files and the check against
files.sha256; the download itself (one `git fetch` of a fixed commit) is not run here.
"""

from __future__ import annotations

import hashlib
import importlib.util
import tomllib
from pathlib import Path

import pytest

MLSBENCH = Path(__file__).resolve().parents[1] / "tasks" / "mlsbench"
_spec = importlib.util.spec_from_file_location("mlsbench_fetch", MLSBENCH / "fetch.py")
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)

LISTED = {name: digest for digest, _, name in
          (line.split(" ", 2) for line in (MLSBENCH / "files.sha256").read_text().splitlines())}


def _rendered(tmp_path: Path, task: str) -> Path:
    """A stand-in for MLS-Bench's rendered task: only the lines fetch.py changes, and a grader script."""
    src = tmp_path / f"mls-bench__{task}"
    (src / "environment").mkdir(parents=True)
    (src / "tests").mkdir()
    (src / "task.toml").write_text(
        f'[task]\nname = "mls-bench/{task}"\n\n[agent]\ntimeout_sec = 18000\n\n'
        "[verifier]\ntimeout_sec = 600\n\n[environment]\ncpus = 4\nallow_internet = true\n")
    (src / "environment" / "Dockerfile").write_text(
        f"FROM {fetch.TASKS[task]['image']}:latest\nCOPY _scaffold/ /workspace/\n")
    (src / "tests" / "test.sh").write_text("#!/bin/bash\n")
    return src


def test_the_file_list_names_exactly_the_two_tasks():
    assert {name.split("/")[0] for name in LISTED} == set(fetch.TASKS)
    assert all(len(digest) == 64 for digest in LISTED.values())


@pytest.mark.parametrize("task", fetch.TASKS)
def test_the_files_written_for_this_repository_are_the_listed_ones(task):
    ours = {f"{task}/environment/docker-compose.yaml": fetch.HARNESS / "docker-compose.yaml",
            f"{task}/resume_prompt.md": fetch.HARNESS / task / "resume_prompt.md"}
    for name, path in ours.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == LISTED[name], name


@pytest.mark.parametrize("task", fetch.TASKS)
def test_build_makes_the_four_changes(tmp_path, task):
    dest = tmp_path / "out" / task
    fetch.build(task, _rendered(tmp_path, task), dest)
    toml = tomllib.loads((dest / "task.toml").read_text(encoding="utf-8"))
    assert toml["task"]["name"] == f"mlsbench/{task}"
    assert toml["task"]["artifact"] == fetch.TASKS[task]["artifact"]
    assert toml["agent"]["timeout_sec"] == 43200 and toml["verifier"]["timeout_sec"] == 600
    assert toml["verifier"]["resources"] == {"cpus": 4, "memory_mb": 8192}
    dockerfile = (dest / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile.startswith(f"FROM {fetch.TASKS[task]['image']}@sha256:")
    assert "COPY _scaffold/ /workspace/\n" in dockerfile and dockerfile.endswith("WORKDIR /app\n")
    assert (dest / "environment" / "docker-compose.yaml").is_file() and (dest / "resume_prompt.md").is_file()
    assert (dest / "tests" / "test.sh").is_file(), "MLS-Bench's own files are copied as they are"


def test_build_stops_on_a_file_it_was_not_written_for(tmp_path):
    task = "ml-active-learning"
    src = _rendered(tmp_path, task)
    (src / "task.toml").write_text('[task]\nname = "something-else"\n')
    with pytest.raises(SystemExit, match="expected exactly one"):
        fetch.build(task, src, tmp_path / "out" / task)


def test_the_check_reports_missing_changed_and_extra_files(tmp_path):
    task = "ml-active-learning"
    (tmp_path / task).mkdir()
    listed = [n for n in LISTED if n.startswith(task + "/")]
    assert fetch.problems(task, tmp_path) == [f"missing: {n}" for n in sorted(listed)]
    (tmp_path / task / "task.toml").write_text("not the listed file")
    (tmp_path / task / "extra.txt").write_text("x")
    found = fetch.problems(task, tmp_path)
    assert f"changed: {task}/task.toml" in found and f"not in files.sha256: {task}/extra.txt" in found


@pytest.mark.parametrize("task", fetch.TASKS)
def test_a_downloaded_task_matches_the_list(task):
    if not (MLSBENCH / task).is_dir():
        pytest.skip(f"{task} is not downloaded (python tasks/mlsbench/fetch.py)")
    assert fetch.problems(task) == []
