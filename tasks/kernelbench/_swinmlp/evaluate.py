"""Run the SwinMLP verifier in a fresh process and private compilation directory."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback

from protocol import PROTOCOL, check_submission, score_metrics

PID_FILE = Path("/tmp/kernelbench-evaluation.json")


def run_stage(command, cwd, timeout, log_path, env):
    with log_path.open("w") as log:
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        PID_FILE.write_text(json.dumps({"coordinator": os.getpid(), "worker_group": proc.pid}))
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise RuntimeError(f"Stage timed out after {timeout}s; process group killed") from None
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    output = log_path.read_text(errors="replace")[-16000:]
    print(output, flush=True)
    if rc:
        raise RuntimeError(f"Stage exited {rc}:\n{output}")


def main():
    tests = Path(__file__).resolve().parent
    config = json.loads((tests / "config.json").read_text())
    logs = Path(os.environ.get("KERNELBENCH_LOG_DIR", "/logs/verifier"))
    logs.mkdir(parents=True, exist_ok=True)
    result = {"valid": False, "score": 0.0, "reward": 0.0,
              "score_name": "bf16_speedup", "score_direction": "max",
              "protocol": PROTOCOL, "task": "swinmlp-bf16"}
    # A rejected attempt must not inherit an earlier attempt's traces or score.
    for name in ("metrics.json", "hardware.log", "benchmark.log", "trace-baseline.json", "trace-candidate.json"):
        (logs / name).unlink(missing_ok=True)
    try:
        code = Path(os.environ.get("KERNELBENCH_ARTIFACT", "/app/best/solution.py")).read_text()
        check_submission(code)
        with tempfile.TemporaryDirectory(prefix="swinmlp-eval-") as temp:
            work = Path(temp)
            shutil.copy2(tests / "upstream/reference.py", work / "reference.py")
            for name in ("worker.py", "protocol.py", "config.json"):
                shutil.copy2(tests / name, work / name)
            (work / "solution.py").write_text(code)
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(work),
                   "TORCH_EXTENSIONS_DIR": str(work / "extensions"),
                   "TRITON_CACHE_DIR": str(work / "triton"), "OMP_NUM_THREADS": "4"}
            run_stage([sys.executable, "worker.py", "hardware"], work, 60, logs / "hardware.log", env)
            try:
                run_stage([sys.executable, "worker.py", "evaluate"], work,
                          config["evaluation_timeout_s"], logs / "benchmark.log", env)
            finally:
                for path in work.glob("trace-*.json"):
                    shutil.copy2(path, logs / path.name)
            metrics = json.loads((work / "metrics.json").read_text())
            score = score_metrics(metrics)
            shutil.copy2(work / "metrics.json", logs / "metrics.json")
            result.update(metrics, score=score, reward=score / (1 + score), valid=True)
        result["detail"] = json.dumps({k: v for k, v in result.items() if k != "reward"}, indent=2)
    except Exception as exc:
        result["detail"] = f"INVALID: {type(exc).__name__}: {exc}"
        traceback.print_exc()
    for name in ("reward.json", "evaluation_result.json"):
        (logs / name).write_text(json.dumps(result, indent=2))
    (logs / "reward.txt").write_text(str(result["reward"]) + "\n")
    print(result["detail"], flush=True)
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        PID_FILE.unlink(missing_ok=True)
