#!/usr/bin/env python3
"""Trusted grader for topopt tasks: parse the crossed design.txt, run the pristine evaluator, write
/logs/verifier/reward.{txt,json} + evaluation_result.json (the harness + shim contract).

Runs inside the verifier for every in-trial submission (the shared shim writes the submission to
TOPOPT_ARTIFACT and calls /tests/test.sh) and once more for the final grade on the crossed
/app/best/design.txt. The agent never has a shell here, and /tests/topopt_eval.py is the judge's
own copy of the evaluator, so an agent edit of /app/topopt_eval.py changes nothing it is scored on.
"""
import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import topopt_eval as te  # noqa: E402

PROTOCOL = "topopt-multiscale-v1"


def main() -> int:
    tests = Path(__file__).resolve().parent
    logs = Path(os.environ.get("TOPOPT_LOG_DIR", "/logs/verifier"))
    logs.mkdir(parents=True, exist_ok=True)
    artifact = Path(os.environ.get("TOPOPT_ARTIFACT", "/app/best/design.txt"))
    problem = te.load_problem(tests / "problem.json")
    result = {"valid": False, "score": 0.0, "reward": 0.0, "score_name": te.SCORE_NAME,
              "score_direction": te.SCORE_DIRECTION, "protocol": PROTOCOL, "task": problem["name"]}
    try:
        rho = te.load_design(artifact, problem)
        result.update(te.evaluate(rho, problem))
    except Exception as exc:  # noqa: BLE001 — a bad artifact is an invalid submission, not a crash
        result["detail"] = f"INVALID: {type(exc).__name__}: {exc}"
        traceback.print_exc()
    if result.get("score") is None:
        result["score"] = 0.0
    (logs / "reward.txt").write_text(f"{float(result['reward'])}\n")
    (logs / "reward.json").write_text(json.dumps(result, indent=2, default=float))
    (logs / "evaluation_result.json").write_text(json.dumps(result, indent=2, default=float))
    print(result["detail"], flush=True)
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
