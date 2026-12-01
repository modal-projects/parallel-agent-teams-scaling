"""Protocols and records for durable run stores."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..backends.base import Mount
from ..task import Trial
from . import layout


@dataclass(frozen=True)
class TrialPaths:
    trial_id: str
    root_rel: str
    agent_logs_rel: str
    artifacts_rel: str
    verifier_logs_rel: str

    # Host/staging paths used by the runner (trusted) while a trial runs.
    root: Path
    agent_logs: Path
    artifacts: Path
    verifier_logs: Path

    # Stable in-container API.
    agent_logs_container: str = layout.AGENT_LOGS_CONTAINER
    verifier_logs_container: str = layout.VERIFIER_LOGS_CONTAINER


@dataclass(frozen=True)
class RunSummary:
    name: str
    rel: str
    group: str | None = None


class RunStore(Protocol):
    run_id: str
    backend_name: str
    local_root: Path

    def trial_paths(self, trial_id: str) -> TrialPaths: ...
    def has_data(self) -> bool: ...
    def init_run(self, config: dict | None) -> None: ...
    def resume(self) -> set[str]: ...
    def replace_tasks(self, task_ids: set[str], config: dict | None) -> tuple[int, int]: ...
    def init_trial(self, trial_id: str) -> TrialPaths: ...
    def append_trial(self, trial: Trial) -> None: ...
    def write_text(self, rel_path: str, text: str) -> None: ...
    def read_text(self, rel_path: str) -> str | None: ...
    def read_text_strict(self, rel_path: str) -> str | None: ...   # None only when absent; errors raise
    def stop_requested(self) -> bool: ...
    def list_runs(self) -> list[RunSummary]: ...
    def mounts_for_agent(self, trial_id: str) -> list[Mount]: ...
    def mounts_for_verifier(self, trial_id: str) -> list[Mount]: ...
    def finalize_trial(self, paths: TrialPaths) -> None: ...
    def artifact_uri(self, trial_id: str) -> str: ...

