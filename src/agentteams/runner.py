"""The runner: drive one run from a spec to graded results.

A run is every sample of one experiment spec. The runner starts each sample (`trial.run_trial` for a
parallel agent, `team.run_team` for a team), `workers` at a time, appends every agent's row to
results.jsonl, and rewrites heartbeat.json so `agentteams status` can tell a live run from a dead one.
It runs in your terminal (`agentteams run <spec>`) or in a function on Modal (`--detach`,
backends/modal_runner.py).

    run_spec(spec)            load a spec and run it: the whole of `agentteams run <spec>`
    execute / execute_teams   run already-loaded samples (parallel agents / teams)
    init_run_store            pick the run dir; resume it if this same runner call created it

If Modal restarts a detached runner, the restart has the same function-call id. `init_run_store` finds
the run dir that call already created and resumes it, so no agent is launched a second time.
"""

from __future__ import annotations

import json
import os
import re
import socket
import string
import subprocess
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .experiment import Experiment, TeamConfig, TrialSpec, load_experiment
from .progress import Spinner
from .stores import LocalRunStore, RunStore
from .stores import layout as store_layout
from .task import Trial, load_task
from .team import run_team
from .trial import prebuild, run_trial


def make_backend(name: str):
    """The backend factory. `modal` is imported lazily so the docker path never requires it installed."""
    if name == "modal":
        from .backends.modal import ModalBackend
        return ModalBackend()
    if name in ("docker", "local"):
        from .backends.docker import LocalDockerBackend
        return LocalDockerBackend()
    raise SystemExit(f"backend must be modal | docker (got {name!r})")


def _spec_task_id(spec: TrialSpec) -> str:
    """Task id without loading the task — `<benchmark>/<name>` from the dir path."""
    d = spec.task_dir.resolve()    # a relative "my-task" has no parent name until resolved
    return f"{d.parent.name}/{d.name}"


def _spec_record_task_id(spec: TrialSpec) -> str:
    """The task id RECORDED in results.jsonl — the real id with an optional `-<variant>` suffix, so one
    task can record several arms while still executing the real task dir."""
    variant = getattr(spec, "task_variant", None)
    base = _spec_task_id(spec)
    return f"{base}-{variant}" if variant else base


def _spec_trial_id(spec: TrialSpec) -> str:
    """The trial id a parallel-agent sample gets — matched against results.jsonl when a run resumes,
    so finished samples aren't re-run."""
    record_id = _spec_record_task_id(spec)
    if spec.replica is not None:
        return store_layout.trial_id(record_id, spec.agent.name, f"rep{spec.replica}")
    return store_layout.trial_id(record_id, spec.agent.name)


def _fmt_score(score) -> str:
    return "n/a" if score is None else f"{score:.2f}"


def agent_slug(agent) -> str:
    """A filesystem-safe `<cli>-<model>` tag for run names (oracle/no-model -> just cli)."""
    spec = agent.spec()
    cli = spec.get("cli") or "agent"
    model = spec.get("model")
    return re.sub(r"[^A-Za-z0-9._-]+", "-", f"{cli}-{model}" if model else cli).strip("-")


def _load_spec_task(spec: TrialSpec):
    """The spec's task, with the spec's verifier_resources merged over the task.toml defaults."""
    task = load_task(spec.task_dir)
    if spec.verifier_resources is not None:
        task.verifier_resources = {**(task.verifier_resources or {}), **spec.verifier_resources}
    return task


def _run_one(spec: TrialSpec, backend, run_store: RunStore, on_phase) -> Trial:
    """Run one parallel agent, turning any failure into an `error` Trial so one bad sample never
    aborts the batch."""
    started = datetime.now(timezone.utc)
    record_task_id = _spec_record_task_id(spec)
    trial_id = _spec_trial_id(spec)
    try:
        task = _load_spec_task(spec)
        return run_trial(
            task, spec.agent, backend,
            run_store=run_store, agent_timeout_s=spec.agent_timeout_s,
            on_phase=on_phase, trial_id=trial_id, record_task_id=record_task_id,
        )
    except Exception as exc:  # noqa: BLE001 — record and continue, don't kill the sweep
        ended = datetime.now(timezone.utc)
        # The TYPE matters as much as the message: several infrastructure failures raise with an EMPTY
        # str(), which would leave nothing to diagnose once the live logs age out.
        detail = f"{type(exc).__name__}: {exc}".rstrip(": ")
        tb = traceback.format_exc()
        print(f"  ERROR in {record_task_id}: {detail}\n{tb}")
        return Trial(
            id=trial_id, config_hash="", task_id=record_task_id, agent=spec.agent.spec(),
            reward=0.0, score=None, status="error",
            usage={"error": detail, "traceback": tb[-4000:]},
            duration_s=round((ended - started).total_seconds(), 2), artifact_path="",
            backend=getattr(backend, "backend_name", "local"),
            started_at=started.isoformat(timespec="milliseconds"),
            ended_at=ended.isoformat(timespec="milliseconds"),
        )


def _unique_tasks(specs: list[TrialSpec]):
    """The distinct tasks across specs (for a one-shot prebuild before fan-out)."""
    seen: set[str] = set()
    for spec in specs:
        if _spec_task_id(spec) in seen:
            continue
        seen.add(_spec_task_id(spec))
        yield load_task(spec.task_dir)


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001 — provenance is best-effort
        return None


def _runner_identity() -> dict:
    """The runner: the process that drives this run (starts the sandboxes, resumes agents, grades). Stamped
    into config.json so a run dir maps back to its process / Modal function call. `modal_call_id` is the
    `fc-…` of a detached runner (backends/modal_runner.py) — the handle to inspect or cancel it; None for
    a run driven from a terminal."""
    ident = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modal_call_id": None,
    }
    try:
        import modal
        ident["modal_call_id"] = modal.current_function_call_id() or None
    except Exception:  # noqa: BLE001 — not inside a Modal function (local run), or modal not installed
        pass
    return ident


class Heartbeat:
    """A liveness beacon for the runner. results.jsonl only updates when an agent finishes,
    so a dead run looks identical to a busy one; this thread rewrites heartbeat.json every INTERVAL_S
    with a fresh timestamp + progress, and `agentteams status` calls a run 'live' iff the beat is recent.

    Use as a context manager: __exit__ stamps a terminal status on EVERY exit — "finished", or "error"
    with the exception message (BaseException included: a detached runner that dies without
    stopping the thread would otherwise keep beating "running")."""

    INTERVAL_S = 30

    def __init__(self, run_store: RunStore, config: dict | None, total: int | None):
        self._store = run_store
        self._runner = store_layout.runner_of(config) or None
        self._total = total
        self._done = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="heartbeat", daemon=True)

    def start(self) -> "Heartbeat":
        self._beat("running")
        self._thread.start()
        return self

    def __enter__(self) -> "Heartbeat":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc is None:
            self.stop("finished")
        else:
            # An exception may name its own terminal status: a refused team restart is `needs_recovery`
            # (team.TeamNeedsRecovery), so that nothing relaunches it as a failed run.
            self.stop(getattr(exc, "heartbeat_status", None) or "error", error=f"{exc_type.__name__}: {exc}")

    def tick(self) -> None:
        with self._lock:
            self._done += 1

    def stop(self, status: str = "finished", *, error: str | None = None) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._beat(status, error=error)

    def _beat(self, status: str, *, error: str | None = None) -> None:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": status,
            "trials_done": self._done,
            "trials_total": self._total,
            "runner": self._runner,
        }
        if error:
            payload["error"] = error
        try:
            self._store.write_text(store_layout.HEARTBEAT_FILE, json.dumps(payload))
        except Exception:  # noqa: BLE001 — observability, never load-bearing
            pass

    def _loop(self) -> None:
        while not self._stop.wait(self.INTERVAL_S):
            self._beat("running")


def run_config(run_name: str, group: str | None, *, specs: list[TrialSpec], workers: int,
                backend: str, team: TeamConfig | None = None, spec_path: str | None = None,
                raw_doc: dict | None = None, mode: str | None = None) -> dict:
    """The run config saved to <run>/config.json: the resolved spec plus provenance (git, time,
    resources) — enough to read what ran and reproduce it."""
    tasks = list(_unique_tasks(specs))
    return {
        "run_name": run_name,
        "mode": mode or run_name,
        "group": group,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "runner": _runner_identity(),
        "git_commit": _git_commit(),
        "spec_path": str(spec_path) if spec_path else None,
        "backend": backend,
        "workers": workers,
        "agent": specs[0].agent.spec() if specs else {},
        "tasks": [t.id for t in tasks],
        "agent_timeout_s": specs[0].agent_timeout_s if specs else None,
        "team": asdict(team) if team else None,
        "resources": {t.id: t.resources for t in tasks},
        "spec": raw_doc,
        # This harness writes a launch record before each team's first sandbox, so a restart that finds
        # none knows that team never launched (team.run_team, restarted=True).
        store_layout.TEAM_LAUNCH_RECORDS: True,
    }


def make_run_store(backend_name: str, run_name: str, group: str | None) -> RunStore:
    if backend_name == "modal":
        from .stores.modal_volume import ModalRunStore
        return ModalRunStore(run_name, group=group)
    return LocalRunStore.from_results_dir(Path(os.environ.get("RESULTS_DIR", "./results")), run_name, group)


def _suffixed_names(base: str, limit: int = 50):
    """Free-name candidates once `base` is taken: base_b, base_c, … then base_2, base_3, …"""
    for ch in string.ascii_lowercase[1:]:  # b..z
        yield f"{base}_{ch}"
    for n in range(2, limit + 1):
        yield f"{base}_{n}"


def _resumable_run_store(backend_name: str, run_name: str, group: str | None,
                         call_id: str | None) -> RunStore | None:
    """If a run dir was already created by THIS runner call, return its store so we re-attach
    instead of starting over. Modal restarts a preempted Function on the same input with the same
    function-call id; we stamp that id into config.json, so a matching dir means "I already started this
    run — a restart brought me back." Without this, the restart would auto-suffix a fresh dir and launch
    every agent again. Run dirs are allocated contiguously (base, _b, _c, …), so we scan until the first
    gap. The call id is read strictly: a transient store error is retried and then raised, never read as
    "absent"."""
    if not call_id:
        return None
    for candidate in (run_name, *_suffixed_names(run_name)):
        probe = make_run_store(backend_name, candidate, group)
        cfg_text = probe.read_text_strict(store_layout.CONFIG_FILE)
        if cfg_text is None:
            if probe.has_data():
                continue   # a dir without config.json: not this call's, keep scanning
            break          # the first gap
        try:
            cfg = json.loads(cfg_text)
        except (json.JSONDecodeError, ValueError):
            cfg = {}
        if store_layout.runner_of(cfg).get("modal_call_id") == call_id:
            return probe
    return None


def init_run_store(backend_name: str, run_name: str, group: str | None, config: dict | None,
                    if_exists: str = "suffix", replace_task_ids: set[str] | None = None) -> tuple[RunStore, bool]:
    """Returns (store, resumed). `resumed` is True when we re-attached to a dir this same runner
    call already created (a Modal restart) — the caller then skips finished samples.

    By default an existing run is never overwritten: a taken name auto-suffixes (name -> name_b -> …).
    `if_exists: replace` reuses the name; when the invocation has task ids, only those rows/dirs go."""
    if if_exists not in {"suffix", "replace"}:
        raise SystemExit(f"run-store: if_exists must be suffix|replace (got {if_exists!r})")
    call_id = store_layout.runner_of(config).get("modal_call_id")
    resumed = _resumable_run_store(backend_name, run_name, group, call_id)
    if resumed is not None:
        print(f"  '{resumed.run_id}' was started by this runner call ({call_id}) — Modal restarted "
              f"it; resuming (skipping finished samples) instead of starting over")
        return resumed, True
    store = make_run_store(backend_name, run_name, group)
    if store.has_data() and if_exists == "replace":
        loc = f"{group}/{run_name}" if group else run_name
        if replace_task_ids:
            rows, trials = store.replace_tasks(replace_task_ids, config)
            print(f"  '{loc}' already has results — replacing task(s) {', '.join(sorted(replace_task_ids))} "
                  f"because if_exists=replace ({rows} row(s), {trials} trial dir(s))")
            return store, False
        print(f"  '{loc}' already has results — replacing it because if_exists=replace")
    elif store.has_data():
        original = run_name
        for candidate in _suffixed_names(run_name):
            probe = make_run_store(backend_name, candidate, group)
            if not probe.has_data():
                store, run_name = probe, candidate
                break
        else:
            raise SystemExit(f"run-store: too many runs named like {original!r}; pass --run-name")
        loc = f"{group}/{original}" if group else original
        print(f"  '{loc}' already has results — writing to '{run_name}' instead "
              f"(auto-suffix keeps the prior run; pass --run-name to override)")
        if config is not None and "run_name" in config:
            config["run_name"] = run_name
    store.init_run(config)
    return store, False


def _results_target(store: RunStore, name: str = store_layout.RESULTS_FILE) -> str:
    if getattr(store, "backend_name", "local") == "modal":
        return f"Modal Volume {store.volume_name}:{store.run_id}/{name}"
    return str(store.local_root / name)


def execute(specs: list[TrialSpec], run_name: str, workers: int = 1, *, group: str | None = None,
             config: dict | None = None, backend_name: str = "docker", if_exists: str = "suffix") -> int:
    """Parallel agents: one independent agent per spec, `workers` at a time."""
    replace_task_ids = {_spec_record_task_id(spec) for spec in specs}
    run_store, resumed = init_run_store(backend_name, run_name, group, config, if_exists,
                                         replace_task_ids=replace_task_ids)
    if resumed:
        done_ids = run_store.resume()
        kept = [s for s in specs if _spec_trial_id(s) not in done_ids]
        print(f"  resume: {len(done_ids)} sample(s) already finished on the store; "
              f"running the remaining {len(kept)} of {len(specs)}")
        specs = kept
        if not specs:
            print(f"\nall samples already finished — nothing to run ({_results_target(run_store)})")
            return 0

    backend = make_backend(backend_name)
    total = len(specs)
    workers = max(1, min(workers, total))
    with Heartbeat(run_store, config, total) as hb:
        if workers == 1:
            for spec in specs:
                print(f"\n=== {spec.agent.name}: {_spec_record_task_id(spec)} ===")
                with Spinner("starting") as sp:
                    trial = _run_one(spec, backend, run_store, sp.set_label)
                run_store.append_trial(trial)
                hb.tick()
                print(f"  -> status={trial.status} reward={trial.reward:.4f} "
                      f"score={_fmt_score(trial.score)} ({trial.duration_s}s)")
        else:
            # Prebuild shared image tags once (workers would otherwise race on `docker build -t <tag>`).
            print(f"prebuilding images for {total} sample(s)…")
            for task in _unique_tasks(specs):
                prebuild(task, backend)
            print(f"running {total} sample(s), {workers} at a time…")
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_run_one, spec, backend, run_store, None): spec for spec in specs}
                for i, fut in enumerate(as_completed(futs), 1):
                    trial = fut.result()  # writes happen in this thread -> no lock needed
                    run_store.append_trial(trial)
                    hb.tick()
                    print(f"  [{i}/{total}] {trial.task_id}  status={trial.status} reward={trial.reward:.4f} "
                          f"score={_fmt_score(trial.score)} ({trial.duration_s}s)")
    print(f"\nwrote {total} row(s) to {_results_target(run_store)}")
    return 0


def execute_teams(exp: Experiment, run_name: str, workers: int, *, group: str | None = None,
                   config: dict | None = None, if_exists: str = "suffix") -> int:
    """Parallel teams: one team of `exp.team.size` agents per spec, `workers` teams at a time. Every
    member's row lands in results.jsonl; the team summaries go to bus/summary.json."""
    team = exp.team
    replace_task_ids = {_spec_record_task_id(spec) for spec in exp.specs}
    run_store, resumed = init_run_store(exp.backend, run_name, group, config, if_exists,
                                         replace_task_ids=replace_task_ids)
    if resumed:
        # Re-attach (a Modal restart): seed local staging from the store so appends keep prior rows.
        # A team is never re-run: run_team(restarted=True) rebuilds its rows, or refuses.
        run_store.resume()
    backend = make_backend(exp.backend)
    print(f"prebuilding images for {len(exp.specs)} team(s)…")
    for task in _unique_tasks(exp.specs):
        prebuild(task, backend)

    append_lock = threading.Lock()
    summaries: list[dict] = []
    with Heartbeat(run_store, config, len(exp.specs) * team.size) as hb:
        def on_trial(trial: Trial) -> None:
            with append_lock:
                run_store.append_trial(trial)
                hb.tick()
            print(f"  {trial.id}  status={trial.status} reward={trial.reward:.4f} "
                  f"score={_fmt_score(trial.score)} ({trial.duration_s}s)")

        def one(spec: TrialSpec) -> dict:
            task = _load_spec_task(spec)
            label = _spec_record_task_id(spec) + (f" rep{spec.replica}" if spec.replica is not None else "")
            print(f"\n=== team of {team.size} ({team.channel}): {spec.agent.name} on {label} ===")
            return run_team(
                task, spec.agent, backend, run_store=run_store,
                size=team.size, channel=team.channel, agent_timeout_s=spec.agent_timeout_s,
                mirror_every_s=team.mirror_every_s, spawn_stagger_s=team.spawn_stagger_s,
                orchestrator_wait_s=team.orchestrator_wait_s,
                orchestrator_idle_wake_s=team.orchestrator_idle_wake_s,
                record_task_id=_spec_record_task_id(spec), replica=spec.replica, restarted=resumed,
                on_trial=on_trial, on_event=lambda m, _l=label: print(f"  [{_l}] {m}"),
            )

        n = max(1, min(workers, len(exp.specs)))
        with ThreadPoolExecutor(max_workers=n) as ex:
            for fut in as_completed([ex.submit(one, spec) for spec in exp.specs]):
                s = fut.result()
                summaries.append(s)
                print(f"  -> team {s['team']}: best score={_fmt_score(s['best_score'])} "
                      f"member={s['best_member']} cost=${s['total_cost_usd']}")
        run_store.write_text("bus/summary.json", json.dumps(summaries, indent=2))
    print(f"\nwrote {len(summaries)} team summary(ies) to {_results_target(run_store, 'bus/summary.json')}; "
          f"member rows are in {store_layout.RESULTS_FILE}")
    return 0


def run_spec(spec_path: str | Path, *, backend: str | None = None, workers: int | None = None,
             group: str | None = None, run_name: str | None = None, if_exists: str | None = None) -> int:
    """Run every sample of an experiment spec (a .yaml) and return the exit code. The keyword arguments
    override the spec's own `backend:`, `workers:`, `group:` and `if_exists:`."""
    exp = load_experiment(spec_path)
    if backend:
        exp.backend = backend
    workers = workers if workers is not None else exp.workers
    raw_doc = yaml.safe_load(Path(spec_path).read_text(encoding="utf-8")) or {}
    group = group or raw_doc.get("group")
    if_exists = if_exists or raw_doc.get("if_exists", "suffix")
    # The run name is `<spec name>__<agent>`, so the same spec run under a second agent gets its own dir.
    mode = exp.name
    run_name = run_name or f"{mode}__{agent_slug(exp.specs[0].agent)}"
    config = run_config(run_name, group, specs=exp.specs, workers=workers, backend=exp.backend,
                        team=exp.team, spec_path=str(spec_path), raw_doc=raw_doc, mode=mode)
    if exp.team is not None:
        return execute_teams(exp, run_name, workers=workers, group=group, config=config, if_exists=if_exists)
    return execute(exp.specs, run_name, workers=workers, group=group, config=config,
                   backend_name=exp.backend, if_exists=if_exists)
