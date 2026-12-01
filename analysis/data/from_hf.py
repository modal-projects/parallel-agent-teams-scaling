"""Rebuild or check the public inputs against the Hugging Face dataset junlinw/autoresearch-solo-vs-forum.

    python analysis/data/from_hf.py check        # every samples.csv row against manifest/agents.csv (~6 MB)
    python analysis/data/from_hf.py checkpoints  # data/checkpoints.csv: Graph Node Classification at hour 6 and 12 (~18 MB)
    python analysis/data/from_hf.py leader       # data/leader_run.json: the Borden forum-5 run of the case study (~2 MB)

Needs `huggingface_hub`. Downloads go to analysis/data/.hf_cache (git-ignored). The figures never call this module;
they read the checked-in files.

check: the manifest has one row per agent. A solo row of samples.csv must equal its agent's final score; a team row
must equal the best final score among the run's members that count (status success/timeout, score not above the
kernel-task plausibility cap; a missing score counts 0). The final score is the manifest's `metric_value` for rows
marked "hf", and its `score_v21` (the grader-v2.1 regrade of KDA Chunk Forward and Kimi-Linear Decode) for rows marked
"hf+grader-v2.1".
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO = "junlinw/autoresearch-solo-vs-forum"
REVISION = "9a961182505a2d8c4da745dc70d675c162ef7459"   # the dataset as of 2026-11-19, which samples.csv was checked against
HERE = Path(__file__).resolve().parent
CACHE = HERE / ".hf_cache"
GOOD = {"success", "timeout"}
KERNEL_CAP = {"kda": 60.0, "mega": 10.0, "swinmlp": 25.0}   # a score above it is a timing exploit (provenance.md, section 3)
SCORE_COLUMN = {"hf": "metric_value", "hf+grader-v2.1": "score_v21"}


def fetch(path: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, local_dir=CACHE))


def ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def manifest():
    agents = list(csv.DictReader(open(fetch("manifest/agents.csv"), newline="")))
    runs = {r["run_id"]: r for r in csv.DictReader(open(fetch("manifest/runs.csv"), newline=""))}
    return agents, runs


def check() -> None:
    agents, _ = manifest()
    by_run = defaultdict(list)
    for a in agents:
        by_run[a["run_id"]].append(a)
    ok = bad = 0
    for r in csv.DictReader(open(HERE / "samples.csv", newline="")):
        column = SCORE_COLUMN[r["source"]]
        val = lambda a: float(a[column]) if a[column] else 0.0
        members = [a for a in by_run.get(r["run_id"], []) if a["status"] in GOOD]
        if r["arm"] == "solo":
            members = [a for a in members if a["agent_id"] == r["agent_id"]]
            expect = val(members[0]) if len(members) == 1 else None
        else:
            scores = [v for v in map(val, members) if v <= KERNEL_CAP.get(r["task"], math.inf)]
            expect = max(scores) if scores else None
        if expect is None:
            bad += 1
            print("not in the dataset:", r["run_id"], r["agent_id"])
        elif abs(expect - float(r["score"])) > 1e-6:
            bad += 1
            print(f"score differs: {r['run_id']} {r['agent_id']} samples.csv {float(r['score']):.4f} vs dataset {expect:.4f}")
        else:
            ok += 1
    print(f"{ok} rows match the dataset, {bad} differ")
    sys.exit(1 if bad else 0)


def checkpoints() -> None:
    """Best valid dev-judge score of every Graph Node Classification agent by hour 6 and hour 12 of its run (all
    usable solo runs and all usable teams of two). The agents are the ones the final-score pools use: status
    success/timeout (an infrastructure death is not a sample), no valid submission by the cutoff = 0. A team of two at
    hour 6 is the better of its members' hour-6 scores. Every run was scheduled for 12 hours, so hour 6 is a cutoff
    of a 12-hour run, not a separate 6-hour experiment."""
    agents, runs = manifest()
    keep = {k: r for k, r in runs.items() if r["model"] == "qwen3.8-27b" and r["task"] == "graph"
            and r["usable"] == "True" and (r["arm"] == "solo" or r["N"] == "2")}
    events = defaultdict(dict)
    for run in keep.values():
        for line_no, line in enumerate(open(fetch(run["path"] + "/submissions.jsonl")), 1):
            e = json.loads(line)
            s = e.get("score")
            if e.get("status") != "done" or e.get("valid") is not True:
                continue
            if not isinstance(s, (int, float)) or not math.isfinite(s) or not 0 <= s <= 100:
                continue
            uid = e.get("submission_uuid") or e.get("uuid") or f"line_{line_no}"
            events[run["run_id"], e["agent_id"]][uid] = (s, ts(e["ts"]))
    rows, teams = [], defaultdict(list)
    for a in agents:
        if a["run_id"] not in keep or a["status"] not in GOOD:
            continue
        start = ts(a["started_at"])
        ev = list(events[a["run_id"], a["agent_id"]].values())
        for hours in (6, 12):
            got = [s for s, t in ev if 0 <= t - start <= hours * 3600]
            score = max(got) if got else 0.0
            if a["arm"] == "solo":
                rows.append(dict(arm="solo", team_size=1, run_id=a["run_id"], agent_id=a["agent_id"], hours=hours,
                                 score=score))
            elif hours == 6:
                teams[a["run_id"]].append(score)
    for run_id, members in sorted(teams.items()):
        assert len(members) >= 1, run_id
        rows.append(dict(arm="forum", team_size=2, run_id=run_id, agent_id="", hours=6, score=max(members)))
    cols = ["model", "task", "arm", "team_size", "run_id", "agent_id", "hours", "measure", "score", "n_members",
            "input_tokens", "cache_read_tokens", "output_tokens", "reasoning_tokens", "source"]
    with open(HERE / "checkpoints.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "model": "qwen3.8-27b", "task": "graph", "measure": "checkpoint", "score": repr(float(r["score"])),
                        "n_members": r["team_size"], "input_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0,
                        "reasoning_tokens": 0, "source": "hf:submissions.jsonl"})
    n = defaultdict(list)
    for r in rows:
        n[r["arm"], r["hours"]].append(r["score"])
    print("wrote checkpoints.csv:", {f"{a} {h}h": (len(v), round(sum(v) / len(v), 2)) for (a, h), v in sorted(n.items())})


def leader() -> None:
    """Post times and the judge log of the Borden forum-5 run of the emergent-leader case study (no post text)."""
    base = "data/qwen3.8-27b/borden/forum/edgebench_borden_qwen_forum5_f/"
    run = json.load(open(fetch(base + "run.json")))
    posts = [json.loads(l) for l in open(fetch(base + "forum_posts.jsonl"))]
    judge = [json.loads(l) for l in open(fetch(base + "submissions.jsonl"))]
    out = {"run_id": run["run_id"], "created_at": run["created_at"],
           "posts": [{"id": p["id"], "ts": p["ts"], "author": p["author"]} for p in posts],
           "judge": [{"agent_id": e["agent_id"], "submission_uuid": e["submission_uuid"], "ts": e["ts"],
                      "status": e["status"], "score": e.get("score_raw", e.get("score"))}
                     for e in judge if e["status"] in ("started", "done")]}
    (HERE / "leader_run.json").write_text(json.dumps(out, indent=0) + "\n")
    print(f"wrote leader_run.json: {len(out['posts'])} posts, {len(out['judge'])} judge events")


if __name__ == "__main__":
    {"check": check, "checkpoints": checkpoints, "leader": leader}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
