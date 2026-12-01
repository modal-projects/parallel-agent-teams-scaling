"""Modal Volume-backed run store."""

from __future__ import annotations

import io
import json
import os
import shutil
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from ..backends.base import ModalVolumeMount, Mount
from ..task import Trial
from . import layout
from .base import RunSummary, TrialPaths

RESULTS_VOLUME = os.environ.get("MODAL_RESULTS_VOLUME", "agentteams-results")


def modal_environment_name() -> str | None:
    name = (os.environ.get("MODAL_ENVIRONMENT") or "").strip()
    return name or None


class _PathUploads:
    """The upload state of one remote path (see ModalRunStore.__init__ and _upload)."""

    def __init__(self):
        self.lock = threading.RLock()
        self.started = 0     # uploads started so far; a number for each one
        self.newest = None   # the put() of the newest one


class ModalRunStore:
    backend_name = "modal"
    # How long a write waits for its upload, and again for one retry. Modal's blob upload has no
    # timeout: on 2026-11-02 one heartbeat upload hung 19 h, the final heartbeat waited behind it until
    # Modal's 24 h function timeout, and a script waiting for it kept the model servers up 42 min too long.
    UPLOAD_TIMEOUT_S = 120

    def __init__(
        self,
        run_name: str,
        *,
        group: str | None = None,
        volume_name: str | None = None,
        environment_name: str | None = None,
        staging_root: Path | None = None,
    ):
        import modal

        run_rel = "/".join(
            p for p in (
                layout.sanitize_component(group) if group else "",
                layout.sanitize_component(run_name),
            )
            if p
        )
        self.run_name = layout.sanitize_component(run_name)
        self.group = layout.sanitize_component(group) if group else None
        self.run_id = run_rel
        self.volume_name = volume_name or RESULTS_VOLUME
        self.environment_name = environment_name if environment_name is not None else modal_environment_name()
        self.modal = modal
        self.volume = modal.Volume.from_name(
            self.volume_name,
            environment_name=self.environment_name,
            create_if_missing=True,
            version=2,
        )
        base = staging_root or Path(os.environ.get(
            "MODAL_RESULTS_STAGING_DIR",
            str(Path(tempfile.gettempdir()) / "agentteams-modal-staging"),
        ))
        self.local_root = base / self.run_id
        # One lock per remote path, not one per run: writes to the same file stay in order (results.jsonl
        # appends; a terminal heartbeat after a running one) and a stalled upload holds up only its own
        # file, for at most 2 × UPLOAD_TIMEOUT_S (_upload). With one run-wide lock, one stalled heartbeat
        # upload held up every other write of the run, a team member's included, until it cleared.
        self._paths: dict[str, _PathUploads] = {}
        self._paths_guard = threading.Lock()

    def _path(self, rel_path: str) -> _PathUploads:
        """The upload state of one remote path (see __init__)."""
        with self._paths_guard:
            return self._paths.setdefault(self._remote(rel_path), _PathUploads())

    def _lock(self, rel_path: str):
        return self._path(rel_path).lock

    def _remote(self, rel_path: str = "") -> str:
        rel = str(PurePosixPath(rel_path)) if rel_path else ""
        if rel in ("", "."):
            return f"/{self.run_id}"
        if rel.startswith("/") or ".." in PurePosixPath(rel).parts:
            raise ValueError(f"unsafe run-store path: {rel_path!r}")
        return f"/{self.run_id}/{rel}"

    def _upload(self, rel_path: str, put=None) -> None:
        """Run `put(batch)` in one Volume batch upload, and wait at most UPLOAD_TIMEOUT_S for it to land.

        The upload runs in its own thread, because nothing can interrupt a thread that is blocked in
        Modal's client. If it stalls, this write starts one fresh retry and waits again; if that stalls
        too, the write gives up and the next write of the path tries again. A stalled upload can still
        land later, on top of a newer one (a "running" heartbeat over the "finished" one), so an upload
        that finds a newer one started while it ran uploads the newest again. put=None re-runs the newest."""
        path = self._path(rel_path)
        with path.lock:
            put = put or path.newest
            for attempt in (1, 2):
                done, failed = self._start_upload(rel_path, path, put)
                if done.wait(self.UPLOAD_TIMEOUT_S):
                    if failed:
                        raise failed[0]
                    return
                print(f"[run-store] upload of {self._remote(rel_path)} stalled for {self.UPLOAD_TIMEOUT_S} s "
                      f"(attempt {attempt} of 2); left running", flush=True)

    def _start_upload(self, rel_path: str, path: _PathUploads, put) -> tuple[threading.Event, list]:
        """Start one upload in a daemon thread. The caller holds path.lock, so the numbers stay in order."""
        path.started += 1
        n, path.newest = path.started, put
        done, failed = threading.Event(), []

        def run() -> None:
            try:
                with self.volume.batch_upload(force=True) as batch:
                    put(batch)
                overtaken = path.started > n   # read before done is set: the waiting writer holds the lock
            except BaseException as exc:  # noqa: BLE001 — the waiting writer raises it
                failed.append(exc)
                return
            finally:
                done.set()
            if overtaken:
                try:
                    self._upload(rel_path)
                except Exception as exc:  # noqa: BLE001 — the next write of the path tries again
                    print(f"[run-store] re-upload of {self._remote(rel_path)} failed: {exc}", flush=True)

        threading.Thread(target=run, name=f"upload {rel_path}", daemon=True).start()
        return done, failed

    def _upload_text(self, rel_path: str, text: str) -> None:
        data, remote = text.encode("utf-8"), self._remote(rel_path)
        self._upload(rel_path, lambda batch: batch.put_file(io.BytesIO(data), remote))

    def _upload_file(self, local_path: Path, rel_path: str) -> None:
        if not local_path.exists() or not local_path.is_file():
            return
        remote = self._remote(rel_path)
        self._upload(rel_path, lambda batch: batch.put_file(local_path, remote))

    def _upload_dir(self, local_path: Path, rel_path: str) -> None:
        if not local_path.exists() or not local_path.is_dir() or not any(local_path.iterdir()):
            return
        remote = self._remote(rel_path)
        self._upload(rel_path, lambda batch: batch.put_directory(local_path, remote))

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
        or any trial dir on the Volume / in local staging) — drives the CLI's auto-suffix."""
        text = self.read_text(layout.RESULTS_FILE)
        if text and text.strip():
            return True
        try:
            entries = list(self.volume.iterdir(self._remote()))
        except Exception:  # noqa: BLE001 — run dir not on the Volume yet
            return False
        return any(getattr(getattr(e, "type", None), "name", "") == "DIRECTORY" for e in entries)

    def init_run(self, config: dict | None) -> None:
        if self.local_root.exists():
            shutil.rmtree(self.local_root)
        self.local_root.mkdir(parents=True, exist_ok=True)
        try:
            self.volume.remove_file(self._remote(), recursive=True)
        except Exception:
            pass
        self.write_text(layout.RESULTS_FILE, "")
        if config is not None:
            self.write_text(layout.CONFIG_FILE, json.dumps(config, indent=2, default=str))

    def resume(self) -> set[str]:
        """Re-attach to an existing run dir after Modal restarted a preempted runner on the
        same input (modal.com/docs/guide/preemption). Seed local staging from the Volume — otherwise
        append_trial's force-upload of the (empty) local results.jsonl would clobber the prior rows —
        and return the ids of trials that already finished, so the caller can skip re-running them."""
        text = self._read_remote_text(layout.RESULTS_FILE) or ""
        self.local_root.mkdir(parents=True, exist_ok=True)
        (self.local_root / layout.RESULTS_FILE).write_text(text, encoding="utf-8")
        return layout.finished_trial_ids(text)

    def _read_remote_text(self, rel_path: str) -> str | None:
        try:
            return b"".join(self.volume.read_file(self._remote(rel_path))).decode("utf-8")
        except Exception:
            return None

    def replace_tasks(self, task_ids: set[str], config: dict | None) -> tuple[int, int]:
        """Remove existing result rows and trial dirs for task ids that will be rerun."""
        existing = self._read_remote_text(layout.RESULTS_FILE)
        if existing is None:
            existing = self.read_text(layout.RESULTS_FILE) or ""
        if self.local_root.exists():
            shutil.rmtree(self.local_root)
        self.local_root.mkdir(parents=True, exist_ok=True)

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
            try:
                self.volume.remove_file(self._remote(layout.trial_root(trial_id)), recursive=True)
            except Exception:
                pass

        self.write_text(layout.RESULTS_FILE, "".join(kept_lines))
        if config is not None and self._read_remote_text(layout.CONFIG_FILE) is None:
            self.write_text(layout.CONFIG_FILE, json.dumps(config, indent=2, default=str))
        return removed_rows, len(removed_trials)

    def init_trial(self, trial_id: str) -> TrialPaths:
        paths = self.trial_paths(trial_id)
        if paths.root.exists():
            shutil.rmtree(paths.root)
        for d in (paths.agent_logs, paths.artifacts, paths.verifier_logs):
            d.mkdir(parents=True, exist_ok=True)
        try:
            self.volume.remove_file(self._remote(paths.root_rel), recursive=True)
        except Exception:
            pass
        return paths

    def append_trial(self, trial: Trial) -> None:
        row = asdict(trial)
        row["artifact_path"] = self.artifact_uri(trial.id)
        line = json.dumps(row) + "\n"
        with self._lock(layout.RESULTS_FILE):
            p = self.local_root / layout.RESULTS_FILE
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(line)
            # A snapshot, not the path: Modal reads a path again while it uploads, and a stalled upload
            # left running must not read the file while a later append changes it.
            self._upload_text(layout.RESULTS_FILE, p.read_text(encoding="utf-8"))

    def write_text(self, rel_path: str, text: str) -> None:
        rel = Path(rel_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"unsafe run-store path: {rel_path!r}")
        p = self.local_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with self._lock(rel_path):   # the staged copy and the upload stay one step per path
            p.write_text(text, encoding="utf-8")
            self._upload_text(rel_path, text)

    def read_text(self, rel_path: str) -> str | None:
        rel = Path(rel_path)
        if rel.is_absolute() or ".." in rel.parts:
            return None
        p = self.local_root / rel
        try:
            return p.read_text(encoding="utf-8")
        except OSError:
            pass
        try:
            return b"".join(self.volume.read_file(self._remote(rel_path))).decode("utf-8")
        except Exception:
            return None

    def read_text_strict(self, rel_path: str, *, attempts: int = 3, delay_s: float = 2.0) -> str | None:
        """The Volume's copy of `rel_path`, or None only when it does not exist there (Modal raises
        FileNotFoundError for that). Any other Volume error is retried, then raised. Restart detection
        reads through this so that it fails closed: read_text maps every error to None, and a restart
        mistaken for a fresh launch re-runs the whole team."""
        for i in range(attempts):
            try:
                return b"".join(self.volume.read_file(self._remote(rel_path))).decode("utf-8")
            except FileNotFoundError:
                return None
            except Exception:  # noqa: BLE001 — transient API errors: retried, then raised
                if i + 1 == attempts:
                    raise
                time.sleep(delay_s)
        return None

    def stop_requested(self) -> bool:
        """True once a STOP flag file sits at the run root on the Volume (layout.STOP_FILE) — written by
        you or a watcher script; polled every STOP_CHECK_INTERVAL_S by trial.run_agent_phase."""
        return self._read_remote_text(layout.STOP_FILE) is not None

    def list_runs(self) -> list[RunSummary]:
        return [RunSummary(name=self.run_name, rel=self.run_id, group=self.group)]

    def mounts_for_agent(self, trial_id: str) -> list[Mount]:
        paths = self.trial_paths(trial_id)
        return [
            ModalVolumeMount(
                volume_name=self.volume_name,
                environment_name=self.environment_name,
                sub_path=self._remote(paths.agent_logs_rel),
                container_path=paths.agent_logs_container,
            )
        ]

    def mounts_for_verifier(self, trial_id: str) -> list[Mount]:
        paths = self.trial_paths(trial_id)
        return [
            ModalVolumeMount(
                volume_name=self.volume_name,
                environment_name=self.environment_name,
                sub_path=self._remote(paths.verifier_logs_rel),
                container_path=paths.verifier_logs_container,
            )
        ]

    def finalize_trial(self, paths: TrialPaths) -> None:
        # agent.log is gone — the durable agent_output.log (uploaded inside agent_logs below) is the
        # single source for trace + usage. usage_timeline.jsonl is still a trial-root artifact.
        for name in (layout.USAGE_TIMELINE, layout.VERIFIER_LOG,
                     layout.VERIFIER_CONTAINER_LOG, "instruction.md"):
            self._upload_file(paths.root / name, f"{paths.root_rel}/{name}")
        self._upload_dir(paths.artifacts, paths.artifacts_rel)
        self._upload_dir(paths.agent_logs, paths.agent_logs_rel)
        self._upload_dir(paths.verifier_logs, paths.verifier_logs_rel)

    def artifact_uri(self, trial_id: str) -> str:
        return f"modal://{self.volume_name}/{self.run_id}/{layout.trial_artifacts(trial_id)}"
