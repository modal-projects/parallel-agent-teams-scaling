#!/usr/bin/env python3
"""Send one immutable candidate to the H100 judge; preserve the best valid one."""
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


def usage():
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


def promote(code, score, submission_uuid):
    if not math.isfinite(score) or score <= 0:
        return False
    BEST_DIR.mkdir(parents=True, exist_ok=True)
    with (BEST_DIR / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        meta = BEST_DIR / "result.json"
        previous = json.loads(meta.read_text())["score"] if meta.exists() else 0
        if score <= previous:
            return False
        artifact = BEST_DIR / "solution.py"
        temp = BEST_DIR / "solution.tmp"
        temp.write_text(code)
        temp.replace(artifact)
        meta.write_text(json.dumps({"score": score, "submission_uuid": submission_uuid}))
    return True


def main():
    uid = str(uuid.uuid4())
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "/app/solution.py")
    row = {"submission_uuid": uid, "solution_path": str(path), "status": "started"}
    record(row.copy())
    try:
        code = path.read_text()
        if not code.strip():
            raise ValueError("Empty solution")
        runs = LOG_DIR / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{uid}.py").write_text(code)
        row.update(snapshot=f"runs/{uid}.py", code_chars=len(code))
        url = os.environ["JUDGE_URL"].rstrip("/") + "/evaluate"
        req = urllib.request.Request(url, data=json.dumps({"code": code}).encode(),
                                     headers={"Content-Type": "application/json"})
        started = time.monotonic()
        with urllib.request.urlopen(req, timeout=3600) as response:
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
        improved = promote(code, score, uid) if valid else False
        record(row)
        print(f"[submit] uuid={uid} valid={valid} score={row['score']:.8g} new_best={improved}")
        print(row["detail"][:16000])
        print(f"Full feedback: {runs / (uid + '.json')}")
        for path in (Path("/app/peers/scoreboard.md"), Path("/app/peers/forum_digest.md"),
                     Path("/app/peers/leaderboard.md")):
            if path.exists() and path.read_text().strip():
                print("\n" + path.read_text())
        return 0 if valid else 1
    except Exception as exc:
        row.update(status="error", valid=False, error=str(exc), cum_usage=usage())
        record(row)
        print(f"[submit] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
