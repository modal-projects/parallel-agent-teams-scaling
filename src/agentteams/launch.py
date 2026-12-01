"""`agentteams launch <task>`: start agents or teams on Modal without writing a spec by hand.

    agentteams launch tasks/topopt/multiscale-cantilever --agent opus --agents 4 --team forum --hours 2
    agentteams launch ./my-task --agent qwen --agents 10 --team none --hours 1

It writes the spec it runs to runs/<name>.yaml (rerun it with `agentteams run runs/<name>.yaml --detach`),
shows the size of the run, asks before starting, and hands the run to the deployed runner.
"""

from __future__ import annotations

import os
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml

from . import runner
from .experiment import TASKS_DIR, fetch_script, load_experiment, missing_task, resolve_tasks
from .task import load_task

# --agent presets. Every agent runs offline (only the judge, the team channel and the model are
# reachable), so the CLIs' web tools are off.
PRESETS: dict[str, dict] = {
    "opus": {"cli": "claude", "model": "claude-opus-5-5"},
    "sonnet": {"cli": "claude", "model": "claude-sonnet-5-5"},
    "codex": {"cli": "codex", "model": "gpt-5.6-sol", "version": "0.151.0", "reasoning": "high"},
    "qwen": {"cli": "claude", "model": "Qwen/Qwen3.8-27B", "base_url": "${QWEN_BASE_URL}"},
    "deepseek": {"cli": "claude", "model": "deepseek-ai/DeepSeek-V4.1-Flash", "base_url": "${DEEPSEEK_BASE_URL}"},
}
CLIS = ("claude", "codex")      # --agent claude|codex: bring your own --model (and --base-url)
TEAMS = ("forum", "orchestrator", "none")
_PAYS = {"claude": "your Anthropic key or Claude subscription", "codex": "your OpenAI key or ChatGPT plan"}


def agent_block(agent: str, model: str | None, base_url: str | None) -> dict:
    """The spec's `agent:` block for a preset, or for a bare CLI plus --model / --base-url."""
    if agent in PRESETS:
        block = dict(PRESETS[agent])
    elif agent in CLIS:
        if not model:
            raise SystemExit(f"--agent {agent} needs --model (or use a preset: {', '.join(PRESETS)})")
        block = {"cli": agent}
    else:
        raise SystemExit(f"--agent must be one of {', '.join([*PRESETS, *CLIS])} (got {agent!r})")
    if model:
        block["model"] = model
    if base_url:
        if block["cli"] != "claude":
            raise SystemExit("--base-url needs a claude agent (Claude Code talks to the server through a shim)")
        block["base_url"] = base_url
    block["websearch"] = False
    return block


def build_spec(task: str, *, agent: dict, agents: int, team: str, teams: int, hours: float,
               name: str) -> dict:
    if agents < 1 or teams < 1 or hours <= 0:
        raise SystemExit("--agents, --teams and --hours must be positive")
    if team not in TEAMS:
        raise SystemExit(f"--team must be one of {', '.join(TEAMS)}")
    if team != "none" and agents < 2:
        raise SystemExit("a team needs --agents 2 or more (use --team none for one agent)")
    if team == "orchestrator" and agents < 3:
        raise SystemExit("an orchestrated team needs --agents 3 or more (one orchestrator, two workers)")
    spec: dict = {"name": name, "backend": "modal", "tasks": [task], "agent": agent,
                  "agent_timeout_s": int(hours * 3600)}
    if team == "none":
        spec["repeat"] = agents * teams          # independent agents: best-of-N
        spec["workers"] = agents * teams
    else:
        spec["team"] = {"size": agents, "channel": team}
        if agents >= 20:
            spec["team"]["spawn_stagger_s"] = 3   # spread a large team's sandbox starts
        spec["repeat"] = teams
        spec["workers"] = teams
    return spec


def describe(spec: dict, task_dir: Path) -> str:
    """What the run will start, in resource terms (Modal's prices apply to them)."""
    t = load_task(task_dir)
    a = spec["agent"]
    hours = spec["agent_timeout_s"] / 3600
    total = (spec["team"]["size"] * spec["repeat"]) if "team" in spec else spec["repeat"]
    shape = (f"{spec['repeat']} team(s) of {spec['team']['size']} sharing a {spec['team']['channel']}"
             if "team" in spec else f"{total} independent agent(s), scored best-of-{total}")
    res, vres = t.resources, t.verifier_resources or {}
    gpus = int(res.get("gpus") or 0) + int(vres.get("gpus") or 0)
    model = a.get("model") or "the CLI's default model"
    url = os.path.expandvars(a.get("base_url") or "")
    who = f"the server at {url}" if url else _PAYS.get(a["cli"], "your key")
    lines = [
        f"  task      {t.id}  ({task_dir})",
        f"  agents    {shape}",
        f"            each: {a['cli']} with {model}",
        f"  budget    {hours:g} h per agent = {total * hours:g} agent-hours",
        f"  per agent 1 sandbox ({res.get('cpus') or '?'} CPU, {res.get('memory_mb') or '?'} MB) + 1 grader"
        f" ({vres.get('cpus') or res.get('cpus') or '?'} CPU)",
        f"  GPUs      {gpus} per agent = {gpus * total * hours:g} GPU-hours"
        + (f" ({res.get('gpu_type') or vres.get('gpu_type') or 'default type'})" if gpus else ""),
        f"  model     billed to {who}",
    ]
    return "\n".join(lines)


def _default_name(task_dir: Path, agent: str, team: str, agents: int) -> str:
    shape = "solo" if team == "none" else ("forum" if team == "forum" else "orch")
    stamp = datetime.now().strftime("%m%d-%H%M")
    return re.sub(r"[^A-Za-z0-9._-]+", "-", f"{task_dir.name}-{agent}-{shape}{agents}-{stamp}")


def _check_deployed(teams: bool) -> None:
    """Fail now, with the fix, if `agentteams init` has not deployed what the run needs."""
    import modal

    from .backends import modal_runner
    from .channels import CHANNEL_SERVICE, SERVICES_APP

    env = (os.environ.get("MODAL_ENVIRONMENT") or "").strip() or None
    needed = [(modal_runner.APP_NAME, "run_experiment")] + ([(SERVICES_APP, CHANNEL_SERVICE)] if teams else [])
    for app_name, fn in needed:
        try:
            modal.Function.from_name(app_name, fn, environment_name=env).hydrate()
        except Exception:  # noqa: BLE001 — NotFoundError, or no access to the environment
            raise SystemExit(f"{app_name} is not deployed in Modal environment {env or '(default)'}: "
                             "run `agentteams init` first") from None


_RUNNER_OWN = ("AGENTTEAMS_RUNNER_APP", "AGENTTEAMS_RUNNER_SECRETS", "AGENTTEAMS_RUNNER_TIMEOUT_S")


def launch_env(spec_text: str, environ: dict[str, str]) -> dict[str, str]:
    """The variables a detached run takes from this shell: every AGENTTEAMS_* knob (except the runner's own
    deploy settings), and every ${VAR} the spec references (e.g. ${QWEN_BASE_URL}), because the runner
    expands the spec in its own environment."""
    spec_vars = set(re.findall(r"\$\{(\w+)\}", spec_text))
    return {k: v for k, v in environ.items()
            if (k.startswith("AGENTTEAMS_") and k not in _RUNNER_OWN) or k in spec_vars}


def detach_spec(spec: str | Path, *, workers: int | None = None, group: str | None = None,
                run_name: str | None = None) -> tuple[str, str]:
    """Send a spec and the tasks it names to the deployed Modal runner (backends/modal_runner.py).
    Returns (run name, call id) at once; the run continues on Modal."""
    from . import bundle
    from .backends import modal_runner

    spec = Path(spec)
    exp = load_experiment(spec)        # validate (and expand ${VAR}s) here, before anything is sent
    raw_doc = yaml.safe_load(spec.read_text(encoding="utf-8")) or {}
    run_name = run_name or f"{exp.name}__{runner.agent_slug(exp.specs[0].agent)}"
    group = group or raw_doc.get("group")
    data = bundle.make(spec)
    env = launch_env(spec.read_text(encoding="utf-8"), dict(os.environ))
    call_id = modal_runner.spawn(data, workers=workers, group=group, env=env, run_name=run_name)
    return (f"{group}/{run_name}" if group else run_name), call_id


def launch(args) -> int:
    task = args.task
    tasks = resolve_tasks([task], TASKS_DIR)
    task_dir = tasks[0][1]
    if not (task_dir / "task.toml").is_file():
        if fetch_script(task, task_dir):
            raise SystemExit(missing_task(task, task_dir))
        raise SystemExit(f"no task at {task!r} (a task directory holds task.toml; `agentteams task new` makes one)")
    agent = agent_block(args.agent, args.model, args.base_url)
    name = args.name or _default_name(task_dir, args.agent, args.team, args.agents)
    spec = build_spec(task, agent=agent, agents=args.agents, team=args.team, teams=args.teams,
                      hours=args.hours, name=name)
    if "${" in str(agent.get("base_url", "")):
        var = agent["base_url"][2:-1]
        if not os.environ.get(var):
            raise SystemExit(f"--agent {args.agent} reads the model server's URL from {var}: set it in .env "
                             f"(see serving/README.md), or pass --base-url")

    print(f"Run {name}")
    print(describe(spec, task_dir))
    spec_path = Path("runs") / f"{name}.yaml"
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    print(f"  spec      {spec_path}")
    if args.dry_run:
        return 0
    if not args.yes:
        if not sys.stdin.isatty():
            raise SystemExit("not starting without confirmation: pass --yes")
        if input("Start it? [y/N] ").strip().lower() not in ("y", "yes"):
            print("not started")
            return 1
    if args.local:
        return runner.run_spec(spec_path, backend="modal", run_name=name)
    _check_deployed(teams="team" in spec)
    run_name, call_id = detach_spec(spec_path, run_name=name)
    print(f"\nstarted {run_name} on Modal (call {call_id}). You can close this terminal.")
    print(f"  agentteams status {run_name}")
    print(f"  agentteams logs {run_name}")
    print(f"  agentteams stop {run_name}       # end early; agents are still graded")
    print(f"  agentteams results {run_name}")
    return 0
