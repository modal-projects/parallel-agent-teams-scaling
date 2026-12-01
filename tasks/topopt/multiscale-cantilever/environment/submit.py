#!/usr/bin/env python3
"""Send one design to the judge; keep the best valid one at /app/best/design.txt (the graded artifact).

Port of tasks/kernelbench/_shared/submit.py: durable per-submission snapshots under
/logs/agent/runs/<uuid>.txt, `valid` rows in /logs/agent/submissions.jsonl (what a team's peer
channel keys on), best-of promotion, and the peer-board / forum-digest / leaderboard echo.
"""
import fcntl
import glob
import json
import math
import os
from pathlib import Path
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone

LOG_DIR = Path("/logs/agent")
BEST_DIR = Path("/app/best")
DEFAULT_DESIGN = "/app/design.txt"


def usage():
    """Cumulative codex session usage at call time (None for other CLIs / no rollout)."""
    try:
        base = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
        files = glob.glob(str(base / "sessions/**/rollout-*.jsonl"), recursive=True)
        last = None
        for line in Path(max(files, key=os.path.getmtime)).read_text().splitlines():
            try:
                event = json.loads(line)
                payload = event.get("payload") or {}
                if event.get("type") == "event_msg" and payload.get("type") == "token_count":
                    last = (payload.get("info") or {}).get("total_token_usage") or last
            except ValueError:
                continue
        return last
    except (OSError, ValueError):
        return None


def record(row):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    row["ts"] = datetime.now(timezone.utc).isoformat()
    with (LOG_DIR / "submissions.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")


def promote(text, score, submission_uuid):
    """Overwrite /app/best/design.txt only with a strictly better valid score (atomic, locked)."""
    if not math.isfinite(score) or score <= 0:
        return False
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    with (BEST_DIR / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = BEST_DIR / "result.json"
        previous = json.loads(meta.read_text())["score"] if meta.exists() else 0
        if score <= previous:
            return False
        artifact = BEST_DIR / "design.txt"
        temp = BEST_DIR / "design.tmp"
        temp.write_text(text)
        temp.replace(artifact)
        meta.write_text(json.dumps({"score": score, "submission_uuid": submission_uuid}))
    return True


def main():
    uid = str(uuid.uuid4())
    path = Path(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DESIGN)
    row = {"submission_uuid": uid, "solution_path": str(path), "status": "started"}
    record(row.copy())
    try:
        text = path.read_text()
        if not text.strip():
            raise ValueError("Empty design file")
        runs = LOG_DIR / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{uid}.txt").write_text(text)
        row.update(snapshot=f"runs/{uid}.txt", code_chars=len(text))
        url = os.environ["JUDGE_URL"].rstrip("/") + "/evaluate"
        req = urllib.request.Request(url, data=json.dumps({"code": text}).encode(),
                                     headers={"Content-Type": "application/json"})
        started = time.monotonic()
        with urllib.request.urlopen(req, timeout=1800) as response:
            result = json.load(response)
        (runs / f"{uid}.json").write_text(json.dumps(result, indent=2))
        if result.get("status") != "done":
            raise ValueError(str(result))
        score = float(result["score"])
        valid = math.isfinite(score) and score > 0
        row.update(status="done", valid=valid, score=score if valid else 0.0,
                   score_name=result.get("score_name"), score_direction="max",
                   detail=result.get("message", ""), elapsed_seconds=time.monotonic() - started,
                   cum_usage=usage())
        improved = promote(text, score, uid) if valid else False
        record(row)
        print(f"[submit] uuid={uid} valid={valid} score={row['score']:.8g} new_best={improved}")
        print(row["detail"][:4000])
        print(f"Full feedback: {runs / (uid + '.json')}")
        for peer in (Path("/app/peers/scoreboard.md"), Path("/app/peers/forum_digest.md"),
                     Path("/app/peers/leaderboard.md")):
            if peer.exists() and peer.read_text().strip():
                print("\n" + peer.read_text())
        return 0 if valid else 1
    except Exception as exc:
        row.update(status="error", valid=False, error=str(exc), cum_usage=usage())
        record(row)
        print(f"[submit] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
