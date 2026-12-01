"""Tasks: what the agents solve, and the result record of one agent's run.

A task is a self-describing directory:

  instruction.md        the prompt the agent reads
  task.toml             budgets, resources, the deliverable path (`[task].artifact`)
  environment/          the agent's image (Dockerfile); optional docker-compose.yaml `main` service
                        (workspace mounts, env)
  tests/test.sh         the grader; writes /logs/verifier/reward.{txt,json}. The agent never sees it.
  solution/solve.sh     a reference solution (for `agentteams task check`)

It can live anywhere. A task under `tasks/<benchmark>/` with a benchmark named in `sources.py` uses
that benchmark's settings (the paper's tasks). Any other task names its grader in task.toml
(`[task].verifier`, default "shared_judge") and gets the built-in submit tool at /app/submit.py
(sandbox_tools/submit.py). `agentteams task new` writes one. The records below are plain data.
"""

from __future__ import annotations

import secrets
import tomllib
from dataclasses import dataclass
from pathlib import Path

import yaml

from .backends.base import Mount

CUSTOM = "custom"   # Task.source of a task that is not under a benchmark named in sources.py
SUBMIT_TOOL = Path(__file__).resolve().parent / "sandbox_tools" / "submit.py"


@dataclass(frozen=True)
class Verifier:
    """The verifier container — up for the whole trial.

    One container plays both grading roles: (a) it optionally *serves the
    in-trial judge* the agent self-scores against (toggled per agent by
    `judge_during_trial`), and (b) it is where the *final* `tests/test.sh` grade
    runs, via `exec`, after the agent stops. The agent only ever reaches it over
    HTTP, never gets a shell in it — so the official grade stays untamperable.

    Two modes — the only real per-source knowledge:
      "shared"  reuse the agent image and serve a generic shim that runs
                `tests/test.sh` per submission — the SAME grader as the final
                verdict, so there is one grader per task and no duplication.
                The default for any new source.
      "native"  serve an upstream grading engine with its own wire protocol
                (EdgeBench's judge server); `test.sh` still drives it at the end.
    """

    mode: str                         # "shared" | "native"
    port: int                         # in-trial judge port; agent reaches it at judge:<port>
    aliases: list[str]                # network aliases the agent reaches it by, e.g. ["judge"]
    image_context: str | None         # None -> reuse the agent image (shared); else a build context (native)
    dockerfile: str | None            # None -> "Dockerfile" in context
    serve_cmd: list[str] | None       # command that serves the in-trial judge (None -> image entrypoint)
    serve_env: dict[str, str]         # env for the serving container
    mounts: list[Mount]               # extra host->container mounts at start (e.g. algo testdata)
    ready_url: str | None = None      # in-container URL to poll until the grader can actually run
    image_tag: str | None = None      # verifier image tag override. The default tag is per SOURCE, which
                                      # is wrong for sources whose judge image is per TASK (edgebench:
                                      # each task pins its own upstream judge image) — two tasks would
                                      # clobber one tag. None -> the per-source default.


@dataclass
class Task:
    id: str                           # "<source>/<task-name>" — its path under tasks/
    source: str
    root: Path
    instruction: str
    artifact: str                     # the one file that crosses to the verifier, e.g. /app/best/solution.py
    workspace: list[Mount]            # files mounted into /app (compose main.volumes); [] when baked
    agent_env: dict[str, str]         # compose main.environment (e.g. JUDGE_URL) — agent runtime env
    solution_mounts: list[Mount]      # solution/ -> /solution (for the oracle)
    tests_dir: Path                   # pristine grader, mounted only at verify
    environment: Path                 # agent image build context (environment/)
    agent_timeout_s: int
    verifier_timeout_s: int
    verifier_env: dict[str, str]
    resources: dict
    verifier: Verifier | None = None
    verifier_resources: dict | None = None   # CPU/memory/GPU resources for the verifier. Defaults from
                                              # task.toml [verifier.resources]; experiment YAML
                                              # verifier_resources merges over those defaults.
    internet: bool = False                    # task.toml [environment].internet: the task itself needs open
                                              # internet (agent AND verifier sandboxes). No task here does;
                                              # without it both sandboxes reach only their judge/forum/model.


@dataclass
class Trial:
    """One row of results.jsonl: one agent's run on one task, and its grade."""

    id: str
    config_hash: str
    task_id: str
    agent: dict
    reward: float
    score: float | None               # the task's real metric; None when grading never produced
                                      # one — a fabricated 0.0 reads as perfect on min-direction tasks
    status: str                       # success | error | timeout
    usage: dict
    duration_s: float
    artifact_path: str
    backend: str
    started_at: str | None = None     # UTC ISO-8601 wall-clock timestamp
    ended_at: str | None = None       # UTC ISO-8601 wall-clock timestamp
    normalized_score: float | None = None
    normalized_score_unbounded: float | None = None
    score_name: str | None = None
    score_direction: str | None = None


def _subst(host_spec: str, env_dir: Path) -> str | None:
    s = host_spec.replace("${CONTEXT_DIR}", str(env_dir))
    if s.startswith("./"):
        s = str(env_dir / s[2:])
    if "${" in s:
        raise RuntimeError(f"unresolved variable in workspace mount: {host_spec}")
    return s if s.startswith("/") else None  # non-absolute -> a named volume, not a host path


def _parse_main_volumes(compose: dict, env_dir: Path) -> list[Mount]:
    """Read the compose `main` service volumes to reproduce the agent workspace. A task that bakes
    its files into the image declares no volumes -> []."""
    main = ((compose or {}).get("services", {}) or {}).get("main", {}) or {}
    mounts: list[Mount] = []
    for entry in main.get("volumes", []) or []:
        parts = entry.split(":")
        if len(parts) < 2:
            continue  # anonymous volume (e.g. "/app/data")
        host = _subst(parts[0], env_dir)
        if host is None:
            continue
        read_only = len(parts) > 2 and parts[2] == "ro"
        mounts.append((host, parts[1], read_only))
    return mounts


def _parse_main_environment(compose: dict) -> dict[str, str]:
    main = ((compose or {}).get("services", {}) or {}).get("main", {}) or {}
    return {k: str(v) for k, v in (main.get("environment", {}) or {}).items()}


def load_task(task_dir: str | Path) -> Task:
    from .sources import SOURCES, VERIFIER_SHAPES  # lazy: sources.py imports this module

    root = Path(task_dir).resolve()
    if not (root / "task.toml").is_file():
        if (root.parent / "fetch.py").is_file():  # a downloaded benchmark (tasks/mlsbench)
            raise FileNotFoundError(f"{root} is not downloaded yet: run `python {root.parent / 'fetch.py'}` first")
        raise FileNotFoundError(f"{root} is not a task: it has no task.toml (`agentteams task new` writes one)")
    toml = tomllib.loads((root / "task.toml").read_text(encoding="utf-8"))
    task_cfg = toml.get("task", {})
    shape = task_cfg.get("verifier")
    parent = root.parent.name
    if parent in SOURCES and not shape:
        # One of the paper's benchmarks: its verifier and default deliverable come from sources.py.
        source, make_verifier, default_artifact = parent, SOURCES[parent].make_verifier, SOURCES[parent].artifact
    else:
        shape = shape or "shared_judge"
        if shape not in VERIFIER_SHAPES:
            raise ValueError(f"{root}/task.toml: [task].verifier must be one of {sorted(VERIFIER_SHAPES)} "
                             f"(got {shape!r})")
        if not task_cfg.get("artifact"):
            raise ValueError(f"{root}/task.toml: [task].artifact is required (the file the final grade reads)")
        source, make_verifier, default_artifact = CUSTOM, VERIFIER_SHAPES[shape], None

    env_dir = root / "environment"
    compose_file = env_dir / "docker-compose.yaml"
    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8")) if compose_file.is_file() else {}
    environment = toml.get("environment", {})
    artifact = str(task_cfg.get("artifact") or default_artifact)
    workspace = _parse_main_volumes(compose, env_dir)
    agent_env = _parse_main_environment(compose)
    if source == CUSTOM and shape == "shared_judge" and not (env_dir / "submit.py").exists():
        # The built-in submit tool: grades a file with the task's own test.sh and keeps the best one at
        # the artifact path, so a new task needs no submit script of its own.
        workspace.append((str(SUBMIT_TOOL), "/app/submit.py", True))
        agent_env.setdefault("ARTIFACT_PATH", artifact)
        agent_env.setdefault("SCORE_DIRECTION", str(task_cfg.get("score_direction", "max")))

    task = Task(
        id=f"{parent}/{root.name}",
        source=source,
        root=root,
        instruction=(root / "instruction.md").read_text(encoding="utf-8"),
        # The crossing artifact defaults to the source's; a task may override it in task.toml
        # (`[task].artifact`) — each MLS-Bench task names its one editable file.
        artifact=artifact,
        workspace=workspace,
        agent_env=agent_env,
        solution_mounts=[(str(root / "solution"), "/solution", True)],
        tests_dir=root / "tests",
        environment=env_dir,
        agent_timeout_s=int(toml.get("agent", {}).get("timeout_sec", 3600)),
        verifier_timeout_s=int(toml.get("verifier", {}).get("timeout_sec", 600)),
        verifier_env={k: str(v) for k, v in toml.get("verifier", {}).get("env", {}).items()},
        verifier_resources=toml.get("verifier", {}).get("resources") or None,
        resources={
            "cpus": environment.get("cpus"),
            "memory_mb": environment.get("memory_mb"),
            "gpus": environment.get("gpus", 0),
            # GPU type (e.g. "H100", or "H100!" to pin exact hardware on Modal). None -> backend default.
            "gpu_type": environment.get("gpu_type"),
        },
    )
    # A verifier secret written as "auto" (EdgeBench's EDGEBENCH_FINAL_KEY, which lets the final grade skip
    # the judge's cooldown) is drawn fresh here, so its value never sits in a public file. The judge and
    # the final grade both read it from this Task object.
    for k, v in task.verifier_env.items():
        if v == "auto" and k.endswith("_KEY"):
            task.verifier_env[k] = secrets.token_hex(16)
    task.verifier = make_verifier(task)
    task.internet = bool(environment.get("internet", False))
    return task
