"""One loader: every score behind the figures as one tidy table, one row per sample.

A sample is what best-of-N draws: one independent agent (arm "solo", team_size 1) or one team (arm "forum" for the
paper's flat teams, "orch" for orchestrated teams). A team's score is the best score of its members. Columns:

    model, task, arm, team_size, run_id, agent_id   who: agent_id is set for solo rows only
    hours, measure                                   "final" = the end-of-run regrade at hour 12;
                                                     "checkpoint" = best dev-judge score by `hours` (6 or 12)
    score                                            the task metric (score or reward), higher is better
    n_members                                        graded members behind a team row (1 for solo)
    input_tokens, cache_read_tokens,                 recorded usage, summed over a team's graded members
    output_tokens, reasoning_tokens                  (input_tokens = uncached input)
    source                                           where the row comes from (see data/provenance.md)

Files: data/samples.csv (final scores) and data/checkpoints.csv (Graph Node Classification read at hour 6 and 12).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import NamedTuple

DATA = Path(__file__).resolve().parent / "data"
QWEN, DEEPSEEK, GPT = "qwen3.8-27b", "deepseek-v4.1-flash", "gpt-5.6-sol"
EXCLUDED_TASKS = {"exploit"}      # the paper's Browser Exploit task is not part of the public analysis


class Sample(NamedTuple):
    model: str
    task: str
    arm: str
    team_size: int
    run_id: str
    agent_id: str
    hours: float
    measure: str
    score: float
    n_members: int
    input_tokens: int
    cache_read_tokens: int
    output_tokens: int
    reasoning_tokens: int
    source: str


def _read(path: Path) -> list[Sample]:
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.append(Sample(r["model"], r["task"], r["arm"], int(r["team_size"]), r["run_id"], r["agent_id"],
                              float(r["hours"]), r["measure"], float(r["score"]), int(r["n_members"]),
                              int(r["input_tokens"]), int(r["cache_read_tokens"]), int(r["output_tokens"]),
                              int(r["reasoning_tokens"]), r["source"]))
    return out


def load() -> list[Sample]:
    """All samples (final scores and hour checkpoints)."""
    rows = _read(DATA / "samples.csv") + _read(DATA / "checkpoints.csv")
    assert not any(r.task in EXCLUDED_TASKS for r in rows), "excluded task in the public data"
    return rows


_CACHE: list[Sample] | None = None


def samples() -> list[Sample]:
    global _CACHE
    if _CACHE is None:
        _CACHE = load()
    return _CACHE


def select(task: str, arm: str = "solo", k: int = 1, model: str = QWEN, measure: str = "final",
           hours: float = 12) -> list[Sample]:
    return [s for s in samples() if s.task == task and s.arm == arm and s.team_size == k and s.model == model
            and s.measure == measure and s.hours == hours]


def pool(task: str, arm: str = "solo", k: int = 1, model: str = QWEN, measure: str = "final",
         hours: float = 12) -> list[float]:
    """Scores of one pool: solo agents (arm "solo", k=1) or teams of size k (arm "forum" / "orch")."""
    return [s.score for s in select(task, arm, k, model, measure, hours)]


def team_sizes(task: str, arm: str = "forum", model: str = QWEN) -> list[int]:
    return sorted({s.team_size for s in samples() if s.task == task and s.arm == arm and s.model == model
                   and s.measure == "final"})


def tasks(model: str = QWEN, arm: str = "solo") -> list[str]:
    """Tasks that have a pool for this model and arm, in display order."""
    from .style import TASKS
    have = {s.task for s in samples() if s.model == model and s.arm == arm}
    return [t for t in TASKS if t in have]
