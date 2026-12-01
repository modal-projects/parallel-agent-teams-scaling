"""agentteams command line.

Start here:
    agentteams init                                  # once: keys -> Modal Secret, deploy the runner + channels
    agentteams task new <dir>                        # write an example task to edit into your own
    agentteams task check <task>                     # grade the task's reference solution
    agentteams launch <task> --agent opus --agents 4 --team forum --hours 1
    agentteams status [run]                          # all runs, or one run's agents
    agentteams logs <run> [--agent N]                # what an agent is doing
    agentteams stop <run>                            # end a run early; agents are still graded
    agentteams results <run>                         # download scores and team channels
    agentteams console                               # a local page: runs, teams, forums, agents

Specs (the paper's runs are specs under experiments/paper/):
    agentteams run <experiment.yaml> [--backend modal|docker] [--workers N] [--group G] [--run-name R]
    agentteams run <experiment.yaml> --detach                         # same, on the deployed runner

Results go to a run store: ./results/<group>/<run>/ for the docker backend (RESULTS_DIR overrides), or
the Modal Volume `agentteams-results` for the modal backend. Each run holds config.json, results.jsonl
(one row per agent), heartbeat.json, and one directory per agent with its logs and artifacts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

# Before the package imports: trial.py and team.py read AGENTTEAMS_* knobs into constants at import time.
# The .env of the folder you run in (or a parent), not of the installed package.
load_dotenv(find_dotenv(usecwd=True))

from . import runner
from .agents import OracleAgent
from .experiment import TASKS_DIR, TrialSpec


def _detach(args: argparse.Namespace) -> int:
    """`run <spec> --detach`: hand the run to the deployed runner and return at once."""
    if args.if_exists or args.backend == "docker":
        raise SystemExit("--detach runs the spec as written on the modal backend; it takes only --workers, "
                         "--group and --run-name")
    from .launch import detach_spec

    run, call_id = detach_spec(args.spec, workers=args.workers, group=args.group, run_name=args.run_name)
    print(f"started {run} on Modal (call {call_id}); if that name is taken the runner adds a suffix")
    print(f"  agentteams status {run}")
    return 0


def _run(args: argparse.Namespace) -> int:
    if not args.spec.endswith((".yaml", ".yml")):
        raise SystemExit("run takes an experiment .yaml (to start agents on a task without writing one: "
                         "`agentteams launch`)")
    if args.detach:
        return _detach(args)
    return runner.run_spec(args.spec, backend=args.backend, workers=args.workers, group=args.group,
                           run_name=args.run_name, if_exists=args.if_exists)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentteams", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run an experiment spec (a .yaml)")
    run.add_argument("spec", help="an experiment .yaml (experiments/, or runs/<name>.yaml written by `launch`)")
    run.add_argument("--run-name", default=None, help="results subdir (default: <spec name>__<agent>)")
    run.add_argument("--group", default=None, help="nest results under <results>/<group>/ (overrides `group:`)")
    run.add_argument("--workers", type=int, default=None, help="samples run at once (overrides `workers:`)")
    run.add_argument("--backend", choices=["docker", "modal"], default=None, help="overrides `backend:`")
    run.add_argument("--if-exists", choices=["suffix", "replace"], default=None,
                     help="when the run name already has results (default: spec if_exists, else suffix)")
    run.add_argument("--detach", action="store_true",
                     help="run on the deployed Modal runner and return at once (backends/modal_runner.py)")
    run.set_defaults(func=_run)

    _add_quickstart_commands(sub)
    args = parser.parse_args(argv)
    return args.func(args)


def _add_quickstart_commands(sub) -> None:
    """init / task / launch / status / logs / stop / results: the short path for most users."""
    from . import launch, monitor, onboard

    p = sub.add_parser("init", help="one-time setup on Modal: store keys, deploy the runner and channel service")
    p.add_argument("--env", default=None, help="Modal environment (default: MODAL_ENVIRONMENT, else your default)")
    p.add_argument("--yes", action="store_true", help="replace an existing keys Secret without asking")
    p.add_argument("--secret", action="append", default=[], metavar="NAME",
                   help="an existing Modal Secret to give the runner too (repeatable), e.g. one holding a proxy token")
    p.set_defaults(func=onboard.init)

    task = sub.add_parser("task", help="write or check a task")
    tsub = task.add_subparsers(dest="task_cmd", required=True)
    p = tsub.add_parser("new", help="write an example task at <dir> to edit into your own")
    p.add_argument("dir")
    p.set_defaults(func=_task_new)
    p = tsub.add_parser("check", help="grade the task's reference solution (solution/solve.sh)")
    p.add_argument("task", nargs="+", help="task directory (or id under tasks/)")
    p.add_argument("--backend", choices=["modal", "docker"], default="modal")
    p.set_defaults(func=_task_check)

    p = sub.add_parser("launch", help="start agents or a team on a task, on Modal")
    p.add_argument("task", help="task directory, or an id under tasks/ (e.g. topopt/multiscale-cantilever)")
    p.add_argument("--agent", required=True,
                   help=f"preset ({', '.join(launch.PRESETS)}) or a CLI (claude, codex) with --model")
    p.add_argument("--model", default=None, help="model id (overrides the preset's)")
    p.add_argument("--base-url", default=None, help="model server with an Anthropic Messages API (claude only)")
    p.add_argument("--agents", type=int, default=4, help="agents per team, or independent agents with --team none")
    p.add_argument("--team", choices=launch.TEAMS, default="forum",
                   help="forum: agents share a forum; orchestrator: agent_0 assigns work; none: independent")
    p.add_argument("--teams", type=int, default=1, help="independent teams (repeats of the whole setup)")
    p.add_argument("--hours", type=float, default=1.0, help="time budget per agent")
    p.add_argument("--name", default=None, help="run name (default: <task>-<agent>-<team><N>-<time>)")
    p.add_argument("--yes", action="store_true", help="start without asking")
    p.add_argument("--dry-run", action="store_true", help="write the spec and show the run, start nothing")
    p.add_argument("--local", action="store_true", help="drive the run from this terminal instead of the deployed runner")
    p.set_defaults(func=launch.launch)

    p = sub.add_parser("status", help="list runs, or show one run's agents")
    p.add_argument("run", nargs="?", default=None, help="a run to show; omit to list all runs")
    p.add_argument("--store", choices=["modal", "local", "both"], default="both",
                   help="listing only: the Modal results Volume, ./results (docker backend), or both")
    p.add_argument("--group", default=None, help="listing only: runs in this group")
    p.set_defaults(func=lambda a: monitor.status(a.run) if a.run else monitor.list_runs(a.store, a.group))

    p = sub.add_parser("logs", help="what an agent is doing (its CLI transcript)")
    p.add_argument("run")
    p.add_argument("--agent", default=None, help="agent_N / N (team member) or repN (independent agent)")
    p.add_argument("--lines", type=int, default=40)
    p.add_argument("--raw", action="store_true", help="print the CLI's raw JSON stream")
    p.set_defaults(func=lambda a: monitor.logs(a.run, a.agent, a.lines, a.raw))

    p = sub.add_parser("stop", help="end a run early; each agent is still graded on its best submission")
    p.add_argument("run")
    p.set_defaults(func=lambda a: monitor.stop(a.run))

    p = sub.add_parser("results", help="download a run's scores and team channels, and print them")
    p.add_argument("run")
    p.add_argument("--out", default=None, help="directory (default results/<run>)")
    p.set_defaults(func=lambda a: monitor.results(a.run, a.out))

    p = sub.add_parser("console", help="open a local page that shows your runs: teams, forums and agents")
    p.add_argument("--store", choices=["modal", "local", "both"], default="both",
                   help="where to read runs: the Modal results Volume, ./results (docker backend), or both")
    p.add_argument("--results", default=None, help="the local results directory (default: RESULTS_DIR, else ./results)")
    p.add_argument("--group", default=None, help="show only the runs in this group (a store with many runs lists faster)")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--no-open", action="store_true", help="print the address and do not open a browser")
    p.set_defaults(func=_console)


def _console(args: argparse.Namespace) -> int:
    from .console.server import main as console_main

    return console_main(args)


def _task_new(args: argparse.Namespace) -> int:
    from .scaffold import new_task

    root = new_task(args.dir)
    print(f"wrote an example task at {root}: 12 points in a square, scored by their smallest distance.")
    print("  edit instruction.md, environment/Dockerfile, tests/grade.py and solution/solve.sh, then:")
    print(f"  agentteams task check {root}")
    print(f"  agentteams launch {root} --agent opus --agents 4 --team forum --hours 1")
    return 0


def _task_check(args: argparse.Namespace) -> int:
    from .experiment import resolve_tasks

    specs = [TrialSpec(task_dir=Path(d), agent=OracleAgent()) for _, d in resolve_tasks(args.task, TASKS_DIR)]
    config = runner.run_config("task-check", None, specs=specs, workers=1, backend=args.backend)
    return runner.execute(specs, "task-check", config=config, backend_name=args.backend)


if __name__ == "__main__":
    raise SystemExit(main())
