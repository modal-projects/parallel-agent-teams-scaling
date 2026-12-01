"""Prompt composition.

The task's own `instruction.md` is never edited. The harness appends pieces to it, in a fixed order:

  1. a role note, for a team member: the forum note (flat team), or the orchestrator / worker note
     (orchestrated team). A parallel agent gets none.
  2. the time-budget line ("Do not stop until 12 hours from now").

The prose lives in markdown templates under `prompts/`; this module only fills and orders them.
"""

from __future__ import annotations

from pathlib import Path

_PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


def _template(name: str) -> str:
    return (_PROMPTS / name).read_text(encoding="utf-8")


def _append(instruction: str, note: str) -> str:
    return "\n\n".join([instruction.rstrip(), note.rstrip()]) + "\n"


def _format_duration(seconds: int) -> str:
    if seconds % 3600 == 0:
        hours = seconds // 3600
        unit = "hour" if hours == 1 else "hours"
        return f"{hours} {unit}"
    if seconds % 60 == 0:
        minutes = seconds // 60
        unit = "minute" if minutes == 1 else "minutes"
        return f"{minutes} {unit}"
    unit = "second" if seconds == 1 else "seconds"
    return f"{seconds} {unit}"


def resume_instruction(template: str = "resume_prompt.md") -> str:
    """The 'keep going' prompt for auto-resume turns (trial.py). A task may ship its own
    `resume_prompt.md` next to its instruction; the orchestrator and workers get role-specific ones."""
    return _template(template)


def compose_time_instruction(base: str, *, time_budget_s: int) -> str:
    return _append(base, _template("time_budget.md").format(time=_format_duration(time_budget_s)))


def compose_forum_instruction(instruction: str, *, n_peers: int, metric: str = "score") -> str:
    """Flat-team prompt: the shared-forum note. It is the only mention of the forum an agent ever gets;
    nothing is pushed to the agent during the run."""
    return _append(instruction, _template("team_forum_note.md").format(
        n_peers=n_peers, digest_note="", metric=metric))


def compose_orchestrator_instruction(instruction: str, *, me: str, workers: list[str], wait_min: int) -> str:
    """Orchestrated team, the ORCHESTRATOR member: the task (it must understand the task to split it),
    then the role note that teaches the hub-and-spoke tool and the assign -> wait -> re-plan loop."""
    return _append(instruction, _template("team_orchestrator_note.md").format(
        me=me, n_total=len(workers) + 1, n_workers=len(workers), workers=", ".join(workers),
        wait_min=wait_min))


def compose_worker_instruction(instruction: str, *, me: str, orchestrator: str, n_workers: int,
                               wait_min: int) -> str:
    """Orchestrated team, a WORKER member: the task, then the role note — wait for an assignment,
    do it, report, wait."""
    return _append(instruction, _template("team_worker_note.md").format(
        me=me, orchestrator=orchestrator, n_total=n_workers + 1, n_workers=n_workers, wait_min=wait_min))
