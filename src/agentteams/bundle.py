"""A detached run's inputs in one archive: the spec plus every task directory it names.

`agentteams run <spec> --detach` (and `launch`) send this archive with the run, so the deployed runner
never needs a redeploy to see a new spec or task, and tasks can live outside this repo. Inside the
archive the spec's tasks are rewritten to ids under `tasks/`, which is where the runner unpacks them.
"""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import yaml

from .experiment import TASKS_DIR, missing_task, resolve_tasks

SPEC_NAME = "spec.yaml"
MAX_BYTES = 200 * 1024 * 1024        # compressed; a task with large data should bake it into its image
_SKIP_DIRS = {"__pycache__", ".git", ".pytest_cache", ".venv", "node_modules", "results"}


def _is_env_file(name: str) -> bool:
    """`.env` and `.env.<anything>` (keys live there), but not the `.env.example` template."""
    return name == ".env" or (name.startswith(".env.") and name != ".env.example")


def _skip(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    # Never ship a .env: the archive goes to the Modal runner, and a task's environment/ reaches the agent.
    parts = Path(info.name).parts
    if any(p in _SKIP_DIRS or _is_env_file(p) for p in parts) or info.name.endswith(".pyc"):
        return None
    return info


def make(spec_path: str | Path, tasks_dir: Path | None = None) -> bytes:
    """The archive for `spec_path`, as gzipped tar bytes."""
    spec_path = Path(spec_path)
    doc = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    patterns = doc.get("tasks") or ([doc["task"]] if "task" in doc else [])
    if not patterns:
        raise ValueError(f"{spec_path}: spec needs `tasks` (a list) or `task`")
    tasks = resolve_tasks([str(p) for p in patterns], tasks_dir or TASKS_DIR, spec_path.resolve().parent)

    ids: dict[str, str] = {}               # spec key -> id inside the archive
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for key, task_dir in tasks:
            if not (task_dir / "task.toml").is_file():
                raise FileNotFoundError(f"{spec_path}: {missing_task(key, task_dir)}")
            task_id = f"{task_dir.resolve().parent.name}/{task_dir.resolve().name}"
            if task_id in ids.values():
                raise ValueError(f"{spec_path}: two tasks would both be {task_id!r} in the run; rename one")
            ids[key] = task_id
            tar.add(str(task_dir.resolve()), arcname=f"tasks/{task_id}", filter=_skip)
        doc.pop("task", None)
        doc["tasks"] = list(ids.values())
        if doc.get("task_overrides"):
            doc["task_overrides"] = {ids.get(k, k): v for k, v in doc["task_overrides"].items()}
        spec_bytes = yaml.safe_dump(doc, sort_keys=False).encode("utf-8")
        info = tarfile.TarInfo(SPEC_NAME)
        info.size = len(spec_bytes)
        tar.addfile(info, io.BytesIO(spec_bytes))
    data = buf.getvalue()
    if len(data) > MAX_BYTES:
        raise ValueError(f"the run's tasks pack to {len(data) / 1e6:.0f} MB (limit {MAX_BYTES / 1e6:.0f} MB); "
                         "bake large files into the task image instead")
    return data


def extract(data: bytes, dest: str | Path) -> Path:
    """Unpack an archive from `make` into `dest`; returns the spec's path there."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")
    return dest / SPEC_NAME
