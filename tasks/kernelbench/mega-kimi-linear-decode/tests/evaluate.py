"""Trusted coordinator: pristine upstream check, then our documented H100 protocol.

Every submission runs in a new process and temporary directory. This isolates
ordinary crashes and compilation state; it is not a hostile-code security boundary.
"""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback

from protocol import PROTOCOL, check_imports, score_latencies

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
            # Do not leave compiler children or background work competing for the GPU.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    text = log_path.read_text(errors="replace")[-16000:]
    print(text, flush=True)
    if rc:
        raise RuntimeError(f"Stage exited {rc}:\n{text}")
    return text


def main():
    tests = Path(__file__).resolve().parent
    config = json.loads((tests / "config.json").read_text())
    logs = Path(os.environ.get("KERNELBENCH_LOG_DIR", "/logs/verifier"))
    logs.mkdir(parents=True, exist_ok=True)
    result = {"valid": False, "score": 0.0, "reward": 0.0,
              "score_name": "inverse_latency_per_ms", "score_direction": "max",
              "protocol": PROTOCOL, "task": config["task"]}
    try:
        code = Path(os.environ.get("KERNELBENCH_ARTIFACT", "/app/best/solution.py")).read_text()
        check_imports(code, config["mega"])
        with tempfile.TemporaryDirectory(prefix="kb-eval-") as temp:
            root = Path(temp)
            shutil.copytree(tests / "upstream", root / "upstream")
            work = root / "upstream" / "problems" / config["problem"]
            (work / "solution.py").write_text(code)
            for name in ("worker.py", "protocol.py", "config.json"):
                shutil.copy2(tests / name, work / name)
            env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(root / "upstream"),
                   "TORCH_EXTENSIONS_DIR": str(root / "extensions"),
                   "TRITON_CACHE_DIR": str(root / "triton"), "OMP_NUM_THREADS": "4"}
            # Hardware check precedes importing submitted code or running expensive checks.
            run_stage([sys.executable, "worker.py", "hardware"], work, 60, logs / "hardware.log", env)
            check_log = run_stage([sys.executable, "check.py"], work,
                                  config["check_timeout_s"], logs / "correctness.log", env)
            if "PASS" not in check_log.splitlines():
                raise RuntimeError("Upstream correctness checker did not report PASS")
            try:
                run_stage([sys.executable, "worker.py", "evaluate"], work,
                          config["benchmark_timeout_s"], logs / "benchmark.log", env)
            finally:
                for trace in work.glob("trace-*.json"):
                    shutil.copy2(trace, logs / trace.name)
            metrics = json.loads((work / "metrics.json").read_text())
            if len(metrics["shapes"]) != config["num_shapes"]:
                raise ValueError("Incomplete shape sweep")
            score, latency = score_latencies([s["median_us"] for s in metrics["shapes"]])
            result.update(metrics, score=score, geomean_latency_us=latency, valid=True,
                          reward=score / (1.0 + score))
        result["detail"] = json.dumps({k: v for k, v in result.items() if k != "reward"}, indent=2)
    except Exception as exc:
        result["detail"] = f"INVALID: {type(exc).__name__}: {exc}"
        traceback.print_exc()
    (logs / "reward.txt").write_text(str(result["reward"]) + "\n")
    (logs / "reward.json").write_text(json.dumps(result, indent=2))
    (logs / "evaluation_result.json").write_text(json.dumps(result, indent=2))
    print(result["detail"], flush=True)
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        PID_FILE.unlink(missing_ok=True)
