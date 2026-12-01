"""Turn your own agentteams runs into samples.csv rows, so the analysis code can read them.

    python analysis/data/from_runs.py results/paper/qwen38_forum10__claude-Qwen__Qwen3.8-27B [RUN_DIR ...] > mine.csv

Each RUN_DIR is a run directory of the local results store (it holds results.jsonl and config.json). For runs on
the Modal results Volume, download the run first (`modal volume get agentteams-results <group>/<run> results/`).

The rules are the ones provenance.md section 3 gives for the paper's data:
* one row per independent agent (arm "solo") or per team ("forum", or "orch" for an orchestrated team);
* an agent counts when its status is success or timeout; a counted agent with no score scores 0;
* a kernel-task score above the plausibility cap is a timing exploit, and that agent does not count;
* a team counts when at least half of its graded members count (rounded down), and scores its best counted member;
  an orchestrator member is never graded;
* a team row's tokens are summed over its counted members.

To plot your rows with the paper's, point analysis/data.py at a copy of samples.csv with them appended.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

COLUMNS = ["model", "task", "arm", "team_size", "run_id", "agent_id", "hours", "measure", "score", "n_members",
           "input_tokens", "cache_read_tokens", "output_tokens", "reasoning_tokens", "source"]
TASK = {   # task id -> the short name analysis/style.py uses
    "edgebench/dabic-gravity-inversion": "dabic",
    "edgebench/borden-source-inversion": "borden",
    "edgebench/graph-node-classification": "graph",
    "edgebench/ad-placement-optimization": "adplace",
    "edgebench/carleson-formalization": "carleson",
    "mlsbench/mlsys-moe-load-balance": "moe",
    "mlsbench/ml-active-learning": "actlearn",
    "kernelbench/kda-chunk-forward": "kda",
    "kernelbench/mega-kimi-linear-decode": "mega",
    "kernelbench/swinmlp-bf16": "swinmlp",
    "topopt/multiscale-cantilever": "topopt",
}
KERNEL_CAP = {"kda": 60.0, "mega": 10.0, "swinmlp": 25.0}   # ~4x the best real result (provenance.md)
ARM = {None: "solo", "forum": "forum", "orchestrator": "orch"}
TOKENS = ["input_tokens", "cache_read_tokens", "output_tokens", "reasoning_tokens"]


def _task(task_id: str) -> str | None:
    """The short name; a `variant:` suffix (`<id>-<variant>`) is ignored."""
    for full, short in TASK.items():
        if task_id == full or task_id.startswith(full + "-"):
            return short
    return None


def _model(spec: dict) -> str:
    return str(spec.get("model") or spec.get("cli") or "unknown").split("/")[-1].lower()


def _counts(row: dict, task: str) -> bool:
    if row.get("status") not in ("success", "timeout"):
        return False
    score = row.get("score")
    return not (score is not None and task in KERNEL_CAP and score > KERNEL_CAP[task])


def _tokens(rows: list[dict]) -> list[int]:
    return [sum(int((r.get("usage") or {}).get(k) or 0) for r in rows) for k in TOKENS]


def convert(run_dir: Path) -> list[dict]:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    rows = [json.loads(ln) for ln in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    # The agent budget in hours: the spec's agent_timeout_s, else (task.toml default) the longest agent's duration.
    budget_s = config.get("agent_timeout_s") or max((float(r.get("duration_s") or 0) for r in rows), default=0)
    hours = round(float(budget_s) / 3600, 2)   # 12.0 for the paper's runs; 0.33 for a 20-minute smoke
    out: list[dict] = []
    teams: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        task = _task(r.get("task_id", ""))
        if task is None:
            continue
        spec = r.get("agent") or {}
        if spec.get("role") == "orchestrator":
            continue
        if spec.get("channel"):
            teams[re.sub(r"__agent_\d+$", "", r["id"])].append(r)
            continue
        if not _counts(r, task):
            continue
        out.append(dict(zip(COLUMNS, [_model(spec), task, "solo", 1, run_dir.name, r["id"], hours, "final",
                                      float(r.get("score") or 0.0), 1, *_tokens([r]), f"run:{run_dir.name}"])))
    for base, members in teams.items():
        spec = members[0]["agent"]
        task = _task(members[0]["task_id"])
        size = int(spec.get("team_size") or len(members))
        graded = size - (1 if spec.get("channel") == "orchestrator" else 0)
        good = [m for m in members if _counts(m, task)]
        if not good or len(good) < graded // 2:
            continue
        best = max(float(m.get("score") or 0.0) for m in good)
        out.append(dict(zip(COLUMNS, [_model(spec), task, ARM[spec["channel"]], size, base, "", hours, "final",
                                      best, len(good), *_tokens(good), f"run:{run_dir.name}"])))
    return out


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    w = csv.DictWriter(sys.stdout, fieldnames=COLUMNS)
    w.writeheader()
    for d in argv:
        for row in convert(Path(d)):
            w.writerow(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
