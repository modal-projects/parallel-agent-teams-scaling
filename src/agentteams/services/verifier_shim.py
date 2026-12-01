#!/usr/bin/env python3
"""Generic in-trial judge for the `shared_judge` verifier shape (sources.py).

Scores a submission by running the task's own `tests/test.sh` — the SAME grader
the harness runs for the final verdict. One grader per task, no duplication.

The harness mounts this into the verifier container (which, in shared mode, is
just the agent image) and runs it as the serve command. It speaks the same HTTP
contract the agent's `submit.py` already expects: `GET /health`, `POST /evaluate
{code}` -> `{status, score, score_name, score_direction, message}`.

Submissions are serialized (one `test.sh` at a time). The agent never gets a
shell here — only this endpoint — so it cannot tamper with grading. The endpoint
returns the task score and feedback, but intentionally hides normalized reward
fields so a perfect reward is not an agent-visible stop signal.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = int(os.environ.get("PORT", "8082"))
ARTIFACT = Path(os.environ.get("ARTIFACT_PATH", "/app/solution.py"))
TEST_CMD = ["bash", "/tests/test.sh"]
REWARD_TXT = Path("/logs/verifier/reward.txt")
REWARD_JSON = Path("/logs/verifier/reward.json")
EVAL_JSON = Path("/logs/verifier/evaluation_result.json")
MAX_SUBMISSION_BYTES = 5_000_000

_lock = threading.Lock()


def grade(code: str) -> dict:
    """Write the submission to the artifact path and run the task's test.sh,
    then read back the reward it produced. Serialized across requests."""
    with _lock:
        ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
        ARTIFACT.write_text(code, encoding="utf-8")
        for p in (REWARD_TXT, REWARD_JSON, EVAL_JSON):
            try:
                p.unlink()
            except FileNotFoundError:
                pass

        proc = subprocess.run(TEST_CMD, capture_output=True, text=True)

        reward = 0.0
        try:
            reward = float(REWARD_TXT.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pass
        score = reward * 100.0
        score_name = None
        score_direction = None
        valid = None
        try:
            rj = json.loads(REWARD_JSON.read_text(encoding="utf-8"))
            reward = float(rj.get("reward", reward))
            score = float(rj.get("score", score))
            score_name = rj.get("score_name")
            score_direction = rj.get("score_direction")
            valid = rj.get("valid")
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        message = ""
        try:
            ej = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
            message = str(ej.get("detail", "") or "")
        except (OSError, ValueError, json.JSONDecodeError):
            pass
        if not message:
            message = (proc.stdout or "")[-800:]
        return {
            "status": "done",
            "score": score,
            "score_name": score_name,
            "score_direction": score_direction,
            "valid": valid,             # reward.json's own verdict, when the grader writes one
            "message": message,
        }


class JudgeHandler(BaseHTTPRequestHandler):
    server_version = "AgentteamsSharedJudge/1.0"

    def _write_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/health", "/problems"):  # /problems: algo-style readiness probe
            self._write_json(200, {"status": "ok"})
            return
        self._write_json(404, {"status": "error", "error": "not found"})

    def do_POST(self) -> None:
        if self.path != "/evaluate":
            self._write_json(404, {"status": "error", "error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._write_json(400, {"status": "error", "error": "invalid content length"})
            return
        if length <= 0 or length > MAX_SUBMISSION_BYTES:
            self._write_json(413, {"status": "error", "error": "bad submission size"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            code = payload.get("code")
            if not isinstance(code, str) or not code.strip():
                raise ValueError("request JSON must include non-empty string field 'code'")
            result = grade(code)
            self._write_json(200, result)
        except Exception as exc:  # noqa: BLE001 — never 500 the agent; report as a failed eval
            self._write_json(
                200,
                {
                    "status": "error",
                    "score": 0.0,
                    "message": str(exc),
                },
            )

    def log_message(self, fmt: str, *args: object) -> None:
        return


def main() -> None:
    ThreadingHTTPServer(("0.0.0.0", PORT), JudgeHandler).serve_forever()


if __name__ == "__main__":
    main()
