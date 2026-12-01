"""Stop a straggling GPU evaluation before final grading starts.

The generic final-grade cleanup kills test.sh but cannot discover compiler/CUDA
workers in their own process group. Kill the coordinator first so it cannot
start another stage, then its entire recorded worker group.
"""
import json
import os
from pathlib import Path
import signal


def main():
    path = Path("/tmp/kernelbench-evaluation.json")
    try:
        pids = json.loads(path.read_text())
    except FileNotFoundError:
        return
    coordinator = int(pids["coordinator"])
    try:
        cmd = Path(f"/proc/{coordinator}/cmdline").read_bytes()
        if b"evaluate.py" not in cmd:
            raise RuntimeError("Stale evaluation PID; refusing to kill an unrelated process")
        os.kill(coordinator, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except FileNotFoundError:
        pass
    try:
        os.killpg(int(pids["worker_group"]), signal.SIGKILL)
    except ProcessLookupError:
        pass
    path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
