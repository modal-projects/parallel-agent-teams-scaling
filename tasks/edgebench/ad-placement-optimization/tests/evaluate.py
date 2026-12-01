#!/usr/bin/env python3
"""Final grade for EdgeBench tasks — EdgeBench's official selection policy
(valid_then_score or score_first, per EDGEBENCH_SELECTION).

Runs inside the judge/verifier container (the agent never had a shell here).
The score of record is the best valid score across all evals the judge server
recorded — the same "best score across all submissions" rule SForge applies.

Authority order:
  1. GET /history from the judge server — its in-memory reports, which the
     demoted eval user (running agent-submitted code) can never touch. Also the
     only place queued/running evals are visible, so we DRAIN pending evals
     first (SForge drains 900s; our evals are serialized so we allow more).
  2. /logs/verifier/judge_history.jsonl (root-owned) if the server is gone.

If the judge is unreachable AND left no history, this writes NO reward file and
exits nonzero: the harness then records status=error instead of a silent 0 that
would mask real agent work (a verifier that dies mid-run must not read as a score of 0).

Fallback: if nothing was ever evaluated but a crossed-in last_submission.tar.gz
exists, submit it once (kind=final bypasses the cooldown) and use that result.

Writes the harness score contract:
  /logs/verifier/reward.txt    reward on 0-1 (EdgeBench points / 100, clamped)
  /logs/verifier/reward.json   score = EdgeBench points (0-100, the leaderboard
                               scale), score_direction max, normalized_score = reward
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

JUDGE_URL = os.environ.get("JUDGE_URL", "http://127.0.0.1:8085")
HISTORY = Path("/logs/verifier/judge_history.jsonl")
ARTIFACT = Path("/app/last_submission.tar.gz")
REWARD_TXT = Path("/logs/verifier/reward.txt")
REWARD_JSON = Path("/logs/verifier/reward.json")
JUDGE_RESULT_JSON = Path("/logs/verifier/judge_result.json")
EVAL_TIMEOUT = float(os.environ.get("EDGEBENCH_EVAL_TIMEOUT", "21600"))
# How long to wait for queued/running evals before selecting. SForge waits 900s;
# our evals are serialized in this same container, so a submission from the last
# hours of the run may legitimately still be in flight at agent stop.
DRAIN_TIMEOUT = float(os.environ.get("EDGEBENCH_DRAIN_TIMEOUT", "5400"))
POLL_INTERVAL = 15.0
PENDING = ("queued", "running")
# SForge selection policy (selection.py). dabic/graph use valid_then_score (drop valid=false
# rows first); borden uses score_first (ignore `valid`, take the best score). Set per task
# in task.toml. pass_rate_first is sforge's default (used when a task JSON declares no
# selection — carleson).
SELECTION = os.environ.get("EDGEBENCH_SELECTION", "valid_then_score")
SCORE_DIRECTION = os.environ.get("EDGEBENCH_SCORE_DIRECTION", "maximize")


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode())


def server_history() -> list[dict] | None:
    """The judge server's in-memory reports, or None when the server is unreachable."""
    try:
        return _get(f"{JUDGE_URL}/history").get("history", [])
    except Exception as exc:  # noqa: BLE001
        print(f"judge server unreachable: {exc}")
        return None


def drain(deadline_s: float) -> list[dict] | None:
    """Wait for pending (queued/running) evals — every completed submission must
    count toward best-of, as the agent was promised. Returns the final history."""
    rows = server_history()
    if rows is None:
        return None
    deadline = time.time() + deadline_s
    while any(r.get("status") in PENDING for r in rows):
        pending = [r.get("round") for r in rows if r.get("status") in PENDING]
        if time.time() >= deadline:
            print(f"WARN: drain budget exhausted with {len(pending)} eval(s) still "
                  f"pending ({pending}) — they will NOT count")
            break
        print(f"draining: {len(pending)} pending eval(s) {pending} ...")
        time.sleep(POLL_INTERVAL)
        refreshed = server_history()
        if refreshed is None:
            break
        rows = refreshed
    return rows


def file_history() -> list[dict]:
    if not HISTORY.exists():
        return []
    rows = []
    for line in HISTORY.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def finite_score(row: dict) -> float | None:
    """The row's score as a finite float, or None when it is missing, non-numeric,
    or nan/inf. nan must never reach selection or the reward clamp: every nan
    comparison is False, so nan silently wins a best-of (`nan > x` is False, so it
    is never beaten) and then `min(1.0, nan)` returns 1.0 — a fake perfect run."""
    try:
        score = float(row.get("score"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def _is_better(new: float, old: float | None) -> bool:
    if old is None:
        return True
    return new < old if SCORE_DIRECTION == "minimize" else new > old


def _score_first(rows: list[dict], *, require_valid: bool) -> dict | None:
    """SForge selection.py: best raw score across completed submissions. When
    require_valid (valid_then_score) also drop valid=false rows first; otherwise
    (score_first) `valid` is ignored entirely. Rows without a finite score are
    skipped."""
    best = None
    best_score = None
    for r in rows:
        if r.get("status") != "done":
            continue
        if require_valid and r.get("valid") is False:
            continue
        score = finite_score(r)
        if score is None:
            continue
        if _is_better(score, best_score):
            best, best_score = r, score
    return best


def _pass_rate_first(rows: list[dict]) -> dict | None:
    """SForge selection.py pass_rate_first (the DEFAULT policy — carleson doesn't declare
    one): higher pass_rate wins; once at 100%, compare raw score. Verbatim semantics
    including the quirk that a row only registers via pass_rate > best_pass_rate, so
    all-zero pass rates select nothing."""
    best = None
    best_score = None
    best_pr = 0.0
    for r in rows:
        if r.get("status") != "done":
            continue
        pr = r.get("pass_rate") or 0.0
        score = finite_score(r)
        if pr < 1.0 or best_pr < 1.0:
            if pr > best_pr:
                best_pr = pr
                best_score = score if score is not None else pr
                best = r
        elif score is not None and _is_better(score, best_score):
            best_score = score
            best = r
    return best


def select_best(rows: list[dict]) -> dict | None:
    """Dispatch on the task's declared SForge selection policy."""
    if SELECTION == "pass_rate_first":
        return _pass_rate_first(rows)
    return _score_first(rows, require_valid=(SELECTION == "valid_then_score"))


def final_eval_artifact() -> dict | None:
    """Submit the crossed-in archive as a final round and wait for its report."""
    if not ARTIFACT.exists() or ARTIFACT.stat().st_size == 0:
        return None
    try:
        req = urllib.request.Request(
            f"{JUDGE_URL}/submit?kind=final", data=ARTIFACT.read_bytes(),
            headers={"Content-Type": "application/gzip",
                     "X-Final-Key": os.environ.get("EDGEBENCH_FINAL_KEY", "")},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            sid = json.loads(r.read().decode())["sid"]
    except Exception as exc:  # noqa: BLE001
        print(f"final eval submit failed: {exc}")
        return None
    print(f"final eval sid={sid} — waiting (up to {EVAL_TIMEOUT:.0f}s)...")
    deadline = time.time() + EVAL_TIMEOUT + 300
    while time.time() < deadline:
        try:
            report = _get(f"{JUDGE_URL}/result/{sid}")
            if report.get("status") in ("done", "error"):
                return report
        except Exception:  # noqa: BLE001
            pass
        time.sleep(POLL_INTERVAL)
    print("final eval timed out")
    return None


def write_reward(best: dict | None, n_evals: int) -> None:
    REWARD_TXT.parent.mkdir(parents=True, exist_ok=True)
    points = None if best is None else finite_score(best)  # 0-100, EdgeBench leaderboard scale
    if points is None:
        # No valid eval ever happened — or the selected one has a non-finite score,
        # which is no grade at all: reward 0, and NO score key. A fabricated score
        # would pollute the real-metric column, and clamping nan would yield 1.0.
        REWARD_TXT.write_text("0.0")
        REWARD_JSON.write_text(json.dumps({
            "reward": 0.0, "score_name": "edgebench_points", "score_direction": "max",
            "n_evals": n_evals,
            "detail": "no valid judged submission" if best is None else
                      f"selected eval has a non-finite score ({best.get('score')!r})",
        }, indent=2))
        JUDGE_RESULT_JSON.write_text(json.dumps({"reward": 0.0, "n_evals": n_evals}, indent=2))
        return
    reward = max(0.0, min(1.0, points / 100.0))
    REWARD_TXT.write_text(str(reward))
    REWARD_JSON.write_text(json.dumps({
        "reward": reward,
        "score": points,
        "score_name": "edgebench_points",
        "score_direction": "max",
        "normalized_score": reward,
        "best_round": best.get("round"),
        "n_evals": n_evals,
    }, indent=2))
    JUDGE_RESULT_JSON.write_text(json.dumps({
        "reward": reward, "score": points, "best_round": best.get("round"),
        "summary": best.get("summary", ""), "metrics": best.get("metrics", {}),
        "n_evals": n_evals,
    }, indent=2))


def main() -> int:
    rows = drain(DRAIN_TIMEOUT)
    if rows is None:
        rows = file_history()
        print(f"falling back to on-disk history: {len(rows)} row(s)")
        if not rows:
            # Judge dead AND no trace of any eval: this is a grading-infrastructure
            # failure, not an agent score — surface it as status=error.
            print("ERROR: judge server dead and no history — refusing to write a reward")
            return 1
    print(f"judge history: {len(rows)} eval(s)")
    best = select_best(rows)
    # Fallback re-eval only when NOTHING was ever judged (the artifact is
    # byte-identical to the last submission, so re-evaluating after a completed
    # or in-flight round adds nothing but eval time).
    if best is None and not rows:
        print("nothing was ever judged — trying the crossed final artifact")
        report = final_eval_artifact()
        if report is not None:
            rows.append(report)
            best = select_best([report])
    if best is not None:
        print(f"best: round={best.get('round')} score={best.get('score')}/100 "
              f"({best.get('summary', '')[:200]})")
    else:
        print("no valid submission — reward 0")
    write_reward(best, len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
