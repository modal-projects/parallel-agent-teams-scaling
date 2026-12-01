"""Experiment specs: one YAML file -> the runs to launch.

An experiment is a set of tasks × one agent, sampled `repeat` times. A sample is one parallel agent,
or — with a `team:` block — one team of `team.size` agents sharing a channel:

    name: borden_qwen_teams10
    group: paper                       # results land in <results>/<group>/<name>__<agent>/
    backend: modal                     # modal | docker
    tasks: [edgebench/borden-source-inversion]   # ids under tasks/, globs (edgebench/*), or task paths
    agent:
      cli: claude                      # claude | codex
      model: Qwen/Qwen3.8-27B
      base_url: ${QWEN_BASE_URL}       # model server with an Anthropic Messages API (claude only); ${VAR} is expanded
      websearch: false
    agent_timeout_s: 43200             # each agent's time budget (12 h)
    team:                              # omit for parallel agents (team size 1)
      size: 10
      channel: forum                   # forum | orchestrator
    repeat: 10                         # independent samples (agents, or teams)
    workers: 10                        # samples run at once

The loader only validates and expands; runner.py runs the result.
"""

from __future__ import annotations

import itertools
import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from .agents.cli_agent import Agent, CliAgent, OracleAgent
from .channels import CHANNELS

TASKS_DIR = Path("tasks")  # task ids are "<benchmark>/<name>" — paths under here


@dataclass
class TrialSpec:
    """One sample to run: a task, an agent, and (for `repeat:`) which replica it is."""

    task_dir: Path
    agent: Agent
    agent_timeout_s: int | None = None
    verifier_resources: dict | None = None   # cpu/memory/GPU for the verifier (merged over task.toml)
    replica: int | None = None               # `repeat:` index; None for a single sample
    task_variant: str | None = None          # `variant:` label appended to the recorded task_id
                                             # (`<id>-<variant>`), so one task can record several arms


@dataclass
class TeamConfig:
    """The `team:` block. Absent -> every sample is one parallel agent."""

    size: int
    channel: str                      # forum | orchestrator
    mirror_every_s: int = 1800        # how often the host copies the channel into the run store
    spawn_stagger_s: float = 0.0      # seconds between member spawns (large teams: a few seconds)
    orchestrator_wait_s: int = 240    # `orch.py wait` blocks this long before returning empty
    orchestrator_idle_wake_s: int = 60  # the orchestrator's `wait` also returns once a worker has had no
                                        # assignment this long (0 = inbox-only)


@dataclass
class Experiment:
    name: str
    backend: str
    specs: list[TrialSpec]
    workers: int = 1                  # samples run at once (CLI --workers overrides)
    team: TeamConfig | None = None


def _expand(value: str | None, what: str) -> str | None:
    if value is None:
        return None
    out = os.path.expandvars(str(value))
    if "${" in out or out.startswith("$"):
        raise ValueError(f"{what}: environment variable in {value!r} is not set")
    return out


def _make_agent(d: dict) -> Agent:
    d = dict(d)
    cli = d.pop("cli", None)
    judge_setting_explicit = "judge_during_trial" in d
    uses_judge = bool(d.pop("judge_during_trial", True))
    websearch = bool(d.pop("websearch", True))
    internet = bool(d.pop("internet", False))
    if cli in (None, "oracle"):
        # Most reference solve.sh scripts only write the final artifact, so the oracle skips the judge;
        # EdgeBench's submit through their live judge, so an explicit setting is honored.
        return OracleAgent(uses_judge=uses_judge if judge_setting_explicit else False)
    if cli not in ("claude", "codex"):
        raise ValueError(f"agent.cli must be claude | codex (got {cli!r})")
    # AGENTTEAMS_BASE_URL and AGENTTEAMS_MODEL (set per launch) outrank the yaml, so one spec can be
    # pointed at another endpoint, or at another server and the model it serves, without a copy.
    base_url = os.environ.get("AGENTTEAMS_BASE_URL", "").strip() or _expand(d.pop("base_url", None), "agent.base_url")
    model = os.environ.get("AGENTTEAMS_MODEL", "").strip() or d.get("model")
    d.pop("model", None)
    agent = CliAgent(
        cli=cli,
        model=model,
        version=d.pop("version", None),
        uses_judge=uses_judge,
        websearch=websearch,
        base_url=base_url,
        reasoning=d.pop("reasoning", None),
        internet=internet,
    )
    d.pop("base_url", None)
    if d:
        raise ValueError(f"agent: unknown key(s) {sorted(d)}")
    return agent


def resolve_tasks(patterns: list[str], tasks_dir: Path, spec_dir: Path | None = None) -> list[tuple[str, Path]]:
    """Each task a spec names, as (key, directory). A pattern is a task id under tasks/
    (`topopt/multiscale-cantilever`), a glob there (`edgebench/*`), or a path to a task directory
    (relative to the working directory or to the spec). The key is how `task_overrides` refers to it."""
    out: dict[str, Path] = {}
    for pat in patterns:
        if any(c in pat for c in "*?["):
            for p in sorted(tasks_dir.glob(pat)):
                if (p / "task.toml").exists():
                    out.setdefault(f"{p.parent.name}/{p.name}", p)
            continue
        candidates = [tasks_dir / pat, Path(pat).expanduser()]
        if spec_dir is not None:
            candidates.append(spec_dir / pat)
        found = next((c for c in candidates if (c / "task.toml").is_file()), tasks_dir / pat)
        out.setdefault(pat, found)
    return list(out.items())


def fetch_script(name: str, task_dir: Path) -> Path | None:
    """The download script of a task that is not stored in the repository. Such a benchmark (tasks/mlsbench)
    keeps a fetch.py beside its tasks. `name` is what the user typed: a task id (`mlsbench/<task>`), which
    resolves to `task_dir`, or a path (`tasks/mlsbench/<task>`), which is looked at as typed."""
    for folder in (task_dir.parent, Path(name).expanduser().parent):
        if (folder / "fetch.py").is_file():
            return folder / "fetch.py"
    return None


def missing_task(name: str, task_dir: Path) -> str:
    """What to say when `task_dir` holds no task.toml."""
    fetch = fetch_script(name, task_dir)
    if fetch:
        return f"task {name!r} is not downloaded yet: run `python {fetch}` first"
    return f"task {name!r} not found (looked for {task_dir}/task.toml)"


def _parse_team(d: dict | None) -> TeamConfig | None:
    if d is None:
        return None
    known = {f.name for f in TeamConfig.__dataclass_fields__.values()}
    unknown = sorted(set(d) - known)
    if unknown:
        raise ValueError(f"team: unknown key(s) {unknown} (allowed: {sorted(known)})")
    team = TeamConfig(
        size=int(d["size"]), channel=str(d.get("channel", "forum")),
        mirror_every_s=int(d.get("mirror_every_s", 1800)),
        spawn_stagger_s=float(d.get("spawn_stagger_s", 0) or 0),
        orchestrator_wait_s=int(d.get("orchestrator_wait_s", 240)),
        orchestrator_idle_wake_s=int(d.get("orchestrator_idle_wake_s", 60)),
    )
    if team.size < 2:
        raise ValueError("team.size must be >= 2 (omit `team:` for parallel agents)")
    if team.channel not in CHANNELS:
        raise ValueError(f"team.channel must be one of {CHANNELS} (got {team.channel!r})")
    if not 0 <= team.spawn_stagger_s <= 60:
        raise ValueError(f"team.spawn_stagger_s must be 0..60 seconds (got {team.spawn_stagger_s})")
    if team.channel == "orchestrator":
        if not 5 <= team.orchestrator_wait_s <= 1200:
            raise ValueError("team.orchestrator_wait_s must be 5..1200 seconds (orch.py clamps one wait at 1200)")
        if not 0 <= team.orchestrator_idle_wake_s <= team.orchestrator_wait_s:
            raise ValueError("team.orchestrator_idle_wake_s must be 0..orchestrator_wait_s")
    return team


def load_experiment(path: str | Path, tasks_dir: Path | None = None) -> Experiment:
    path = Path(path)
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    tasks_dir = tasks_dir or TASKS_DIR

    patterns = doc.get("tasks") or ([doc["task"]] if "task" in doc else [])
    if not patterns:
        raise ValueError(f"{path}: spec needs `tasks` (a list) or `task`")
    tasks = resolve_tasks([str(p) for p in patterns], tasks_dir, path.resolve().parent)
    agent_d = doc.get("agent") or {}

    overrides = doc.get("task_overrides", {}) or {}
    default_timeout = doc.get("agent_timeout_s")
    default_vresources = doc.get("verifier_resources")
    default_variant = doc.get("variant")
    for v in [default_variant, *(o.get("variant") for o in overrides.values())]:
        if v is not None and not re.fullmatch(r"[A-Za-z0-9._-]+", str(v)):
            raise ValueError(f"{path}: variant must match [A-Za-z0-9._-]+ (got {v!r})")

    repeat = int(doc.get("repeat", 1))
    if repeat < 1:
        raise ValueError(f"{path}: repeat must be >= 1 (got {repeat})")

    specs = [
        TrialSpec(
            task_dir=task_dir,
            agent=_make_agent(agent_d),
            agent_timeout_s=overrides.get(key, {}).get("agent_timeout_s", default_timeout),
            verifier_resources=overrides.get(key, {}).get("verifier_resources", default_vresources),
            replica=(r if repeat > 1 else None),  # None keeps the trial id identical to a single run
            task_variant=overrides.get(key, {}).get("variant", default_variant),
        )
        for (key, task_dir), r in itertools.product(tasks, range(repeat))
    ]
    return Experiment(
        name=doc.get("name", path.stem),
        backend=doc.get("backend", "docker"),
        specs=specs,
        workers=int(doc.get("workers", 1)),
        team=_parse_team(doc.get("team")),
    )
