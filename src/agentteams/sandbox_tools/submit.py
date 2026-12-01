#!/usr/bin/env python3
"""Built-in submit tool, mounted at /app/submit.py for tasks that ship none.

    python3 /app/submit.py <file>      grade <file> with the task's grader; keep the best at $ARTIFACT_PATH
    python3 /app/submit.py --best      show the best score so far

Each call sends the file to the task's judge ($JUDGE_URL), which runs the task's own tests/test.sh,
the same grader as the final grade. The harness reads what this tool writes:

  /logs/agent/submissions.jsonl     one row per graded submission {ts, uuid, valid, score, score_direction}
  /logs/agent/runs/<uuid>.<ext>     the file behind each graded submission
  $ARTIFACT_PATH                    the best valid file so far: what the final grade reads

Stdlib only, so it runs in any task image.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

SUBMISSIONS = Path("/logs/agent/submissions.jsonl")
RUNS_DIR = Path("/logs/agent/runs")
GRADE_TIMEOUT_S = 1800


def _direction() -> str:
    return "min" if os.environ.get("SCORE_DIRECTION", "max").strip().lower() == "min" else "max"


def _best(direction: str) -> dict | None:
    """The best valid row so far, or None."""
    best = None
    try:
        lines = SUBMISSIONS.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        try:
            row = json.loads(line)
            score = float(row.get("score"))
        except (ValueError, TypeError):
            continue
        if not row.get("valid") or not math.isfinite(score):
            continue
        if best is None or (score < best["score"] if direction == "min" else score > best["score"]):
            best = {**row, "score": score}
    return best


def _grade(text: str) -> dict:
    url = os.environ.get("JUDGE_URL")
    if not url:
        sys.exit("submit: no judge in this run ($JUDGE_URL is unset); your file is graded once, at the end")
    req = urllib.request.Request(url.rstrip("/") + "/evaluate", data=json.dumps({"code": text}).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=GRADE_TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"status": "error", "message": f"judge answered HTTP {e.code}"}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return {"status": "error", "message": f"judge unreachable: {e}"}


def main(argv: list[str]) -> int:
    direction = _direction()
    if argv == ["--best"]:
        best = _best(direction)
        print("no valid submission yet" if best is None else f"best score {best['score']} ({best['uuid']})")
        return 0
    if len(argv) != 1 or argv[0].startswith("-"):
        print(__doc__.split("\n\n")[1])
        return 2
    path = Path(argv[0])
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        sys.exit(f"submit: cannot read {path} as text: {e}")
    if not text.strip():
        sys.exit(f"submit: {path} is empty")

    previous = _best(direction)
    result = _grade(text)
    sub_id = uuid.uuid4().hex[:12]
    try:
        score = float(result.get("score"))
    except (TypeError, ValueError):
        score = float("nan")
    valid = result.get("status") == "done" and result.get("valid") is not False and math.isfinite(score)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / f"{sub_id}{path.suffix or '.txt'}").write_text(text, encoding="utf-8")
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "uuid": sub_id, "file": str(path),
           "valid": valid, "score": score if math.isfinite(score) else None, "score_direction": direction}
    SUBMISSIONS.parent.mkdir(parents=True, exist_ok=True)
    with SUBMISSIONS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

    improved = valid and (previous is None or (score < previous["score"] if direction == "min"
                                               else score > previous["score"]))
    if improved:
        artifact = Path(os.environ.get("ARTIFACT_PATH", "/app/best/solution"))
        artifact.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, artifact)

    message = str(result.get("message") or "").strip()
    if not valid:
        print(f"submission {sub_id}: not valid ({result.get('status')})")
    else:
        best = score if improved else previous["score"]
        print(f"submission {sub_id}: score {score} ({'new best' if improved else f'best is still {best}'}; "
              f"{'lower' if direction == 'min' else 'higher'} is better)")
    if message:
        print(message[-2000:])
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
