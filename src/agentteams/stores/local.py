"""Local filesystem-backed run store."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from pathlib import Path

from ..backends.base import LocalMount, Mount
from ..task import Trial
from . import layout
from .base import RunSummary, TrialPaths


class LocalRunStore:
    backend_name = "local"

    def __init__(self, root: Path, *, run_id: str | None = None, group: str | None = None):
        self.local_root = Path(root)
        self.run_id = run_id or self.local_root.name
        self.group = group

    @classmethod
    def from_results_dir(cls, results_dir: Path, run_name: str, group: str | None = None) -> "LocalRunStore":
        root = Path(results_dir) / group / run_name if group else Path(results_dir) / run_name
        rel = f"{group}/{run_name}" if group else run_name
        return cls(root, run_id=rel, group=group)

    def _abs(self, rel_path: str) -> Path:
        rel = Path(rel_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"unsafe run-store path: {rel_path!r}")
        return self.local_root / rel

    def trial_paths(self, trial_id: str) -> TrialPaths:
        root_rel = layout.trial_root(trial_id)
        root = self.local_root / root_rel
        return TrialPaths(
            trial_id=root_rel,
            root_rel=root_rel,
            agent_logs_rel=layout.trial_agent_logs(root_rel),
            artifacts_rel=layout.trial_artifacts(root_rel),
            verifier_logs_rel=layout.trial_verifier_logs(root_rel),
            root=root,
            agent_logs=root / layout.AGENT_LOGS_DIR,
            artifacts=root / layout.ARTIFACTS_DIR,
            verifier_logs=root / layout.VERIFIER_LOGS_DIR,
        )

    def has_data(self) -> bool:
        """True if this run already holds results worth keeping (a non-empty results.jsonl
        or any trial dir) — the CLI checks this to auto-suffix instead of overwriting."""
        if not self.local_root.exists():
            return False
        results = self.local_root / layout.RESULTS_FILE
        if results.is_file() and results.stat().st_size > 0:
            return True
        return any(p.is_dir() for p in self.local_root.iterdir())

    def init_run(self, config: dict | None) -> None:
        if self.local_root.exists():
            shutil.rmtree(self.local_root)
        self.local_root.mkdir(parents=True, exist_ok=True)
        self.write_text(layout.RESULTS_FILE, "")
        if config is not None:
            self.write_text(layout.CONFIG_FILE, json.dumps(config, indent=2, default=str))

    def resume(self) -> set[str]:
        """Re-attach to an existing run dir (the local store is already durable, so nothing to seed):
        return the ids of trials that already finished so the caller can skip re-running them."""
        return layout.finished_trial_ids(self.read_text(layout.RESULTS_FILE))

    def replace_tasks(self, task_ids: set[str], config: dict | None) -> tuple[int, int]:
        """Remove existing result rows and trial dirs for task ids that will be rerun."""
        self.local_root.mkdir(parents=True, exist_ok=True)
        existing = self.read_text(layout.RESULTS_FILE) or ""
        kept_lines: list[str] = []
        removed_trials: set[str] = set()
        removed_rows = 0

        for line in existing.splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                kept_lines.append(f"{line}\n")
                continue
            if row.get("task_id") in task_ids:
                removed_rows += 1
                if isinstance(row.get("id"), str):
                    removed_trials.add(row["id"])
                continue
            kept_lines.append(f"{line}\n")

        for trial_id in removed_trials:
            paths = self.trial_paths(trial_id)
            if paths.root.exists():
                shutil.rmtree(paths.root)

        self.write_text(layout.RESULTS_FILE, "".join(kept_lines))
        if config is not None and self.read_text(layout.CONFIG_FILE) is None:
            self.write_text(layout.CONFIG_FILE, json.dumps(config, indent=2, default=str))
        return removed_rows, len(removed_trials)

    def init_trial(self, trial_id: str) -> TrialPaths:
        paths = self.trial_paths(trial_id)
        if paths.root.exists():
            shutil.rmtree(paths.root)
        for d in (paths.agent_logs, paths.artifacts, paths.verifier_logs):
            d.mkdir(parents=True, exist_ok=True)
        return paths

    def append_trial(self, trial: Trial) -> None:
        p = self._abs(layout.RESULTS_FILE)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(trial)) + "\n")

    def write_text(self, rel_path: str, text: str) -> None:
        p = self._abs(rel_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")

    def read_text(self, rel_path: str) -> str | None:
        p = self._abs(rel_path)
        try:
            return p.read_text(encoding="utf-8")
        except OSError:
            return None

    def read_text_strict(self, rel_path: str) -> str | None:
        """Like read_text, but only a missing file reads as None; any other error raises. Restart
        detection reads through this so that it fails closed (see ModalRunStore.read_text_strict)."""
        try:
            return self._abs(rel_path).read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    def stop_requested(self) -> bool:
        """True once a STOP flag file sits at the run root (layout.STOP_FILE) — see trial.run_agent_phase."""
        return self._abs(layout.STOP_FILE).exists()

    def list_runs(self) -> list[RunSummary]:
        return [RunSummary(name=self.local_root.name, rel=self.run_id, group=self.group)]

    def mounts_for_agent(self, trial_id: str) -> list[Mount]:
        paths = self.trial_paths(trial_id)
        return [LocalMount(host_path=str(paths.agent_logs), container_path=paths.agent_logs_container)]

    def mounts_for_verifier(self, trial_id: str) -> list[Mount]:
        paths = self.trial_paths(trial_id)
        return [LocalMount(host_path=str(paths.verifier_logs), container_path=paths.verifier_logs_container)]

    def finalize_trial(self, paths: TrialPaths) -> None:
        return None

    def artifact_uri(self, trial_id: str) -> str:
        return str(self.trial_paths(trial_id).artifacts)
