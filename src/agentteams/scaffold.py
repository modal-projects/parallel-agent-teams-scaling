"""`agentteams task new <dir>`: write a small task that works, to edit into your own.

The example asks agents to spread 12 points in a square. It has a continuous score, so more agents
and more time keep paying, which is the kind of task teams are for. `agentteams task check <dir>`
grades its reference solution (score 1/3).
"""

from __future__ import annotations

import re
from pathlib import Path

TASK_TOML = '''\
[task]
name = "{name}"
# The file the final grade reads. /app/submit.py keeps the agents' best submission here.
artifact = "/app/best/points.txt"
# shared_judge: agents grade their work during the run with `python3 /app/submit.py <file>`.
# final_only:   no grading during the run; one grade at the end.
verifier = "shared_judge"
score_direction = "max"              # max | min: which way the score is better

[agent]
timeout_sec = 3600                   # the default budget per agent; `launch --hours` overrides it

[verifier]
timeout_sec = 300                    # how long one grade may take

[verifier.resources]                 # the grader's container
cpus = 1
memory_mb = 2048

[environment]                        # each agent's container
cpus = 2
memory_mb = 4096
gpus = 0
# gpu_type = "H100"                  # with gpus = 1: the GPU the agent works on
# internet = true                    # default: offline (agents reach only the judge, the team and the model)
'''

INSTRUCTION = '''\
# Spread points in a square

Place 12 points in the unit square [0, 1] x [0, 1] so that the smallest distance between any two
points is as large as possible.

Write the points to a text file, one point per line as `x y`, then submit it:

    python3 /app/submit.py points.txt

`submit.py` grades the file and prints its score: the smallest pairwise distance. Higher is better.
It keeps your best submission, and that file is what counts at the end. Submit as often as you like.

The container is offline. Python 3 with numpy and scipy is installed.
'''

DOCKERFILE = '''\
# The agents' container. The grader runs in a copy of this image, so install what tests/ needs too.
FROM ubuntu:24.04

# bash, curl and ca-certificates are needed to install the agent CLIs; python3 runs the grader.
# Agents are offline (no pip install), so install every library they may want here.
RUN apt-get update && \\
    apt-get install -y --no-install-recommends python3 python3-pip ca-certificates bash curl git ripgrep \\
        python3-numpy python3-scipy && \\
    rm -rf /var/lib/apt/lists/*

# node, for codex agents only (Claude Code installs its own binary).
ENV NVM_DIR="/root/.nvm"
RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash && \\
    . "$NVM_DIR/nvm.sh" && nvm install 22 && nvm alias default 22 && \\
    ln -sf "$(which node)" /usr/local/bin/node && ln -sf "$(which npm)" /usr/local/bin/npm

WORKDIR /app
RUN mkdir -p /app/best
# Starter files for the agents go here, e.g.: COPY starter.py /app/
'''

TEST_SH = '''\
#!/bin/bash
# The grader. It runs in its own container on the submitted file (the artifact path in task.toml), both
# for each `submit.py` call during the run and for the final grade. Agents never see this directory.
# It must write:
#   /logs/verifier/reward.txt    one number in [0, 1]
#   /logs/verifier/reward.json   {"score": <the task's own metric>, "valid": true|false, ...}
set -uo pipefail
mkdir -p /logs/verifier
python3 /tests/grade.py /app/best/points.txt
'''

GRADE_PY = '''\
"""Score a points file: the smallest pairwise distance between 12 points in the unit square."""
import itertools
import json
import math
import sys
from pathlib import Path

N = 12
BEST_KNOWN = 0.389          # about the best known spacing for 12 points; reward = score / BEST_KNOWN, max 1
OUT = Path("/logs/verifier")


def finish(score: float, valid: bool, detail: str) -> None:
    reward = max(0.0, min(1.0, score / BEST_KNOWN)) if valid else 0.0
    (OUT / "reward.txt").write_text(f"{reward}\\n")
    (OUT / "reward.json").write_text(json.dumps({"score": score, "valid": valid, "detail": detail}))
    print(detail)


def main(path: str) -> None:
    try:
        rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
        points = [(float(x), float(y)) for x, y in rows]
    except (OSError, ValueError) as e:
        return finish(0.0, False, f"could not read {path} as `x y` lines: {e}")
    if len(points) != N:
        return finish(0.0, False, f"need exactly {N} points, got {len(points)}")
    if not all(0.0 <= c <= 1.0 and math.isfinite(c) for p in points for c in p):
        return finish(0.0, False, "every coordinate must be in [0, 1]")
    score = min(math.dist(a, b) for a, b in itertools.combinations(points, 2))
    finish(score, True, f"smallest pairwise distance: {score:.6f}")


if __name__ == "__main__":
    main(sys.argv[1])
'''

SOLVE_SH = '''\
#!/bin/bash
# A reference solution, for `agentteams task check`: a 4 x 3 grid, score 1/3. It writes the artifact
# directly; real agents submit with /app/submit.py instead.
set -eu
mkdir -p /app/best
python3 -c "print('\\n'.join(f'{i / 3} {j / 2}' for i in range(4) for j in range(3)))" > /app/best/points.txt
'''

FILES = {
    "task.toml": TASK_TOML,
    "instruction.md": INSTRUCTION,
    "environment/Dockerfile": DOCKERFILE,
    "tests/test.sh": TEST_SH,
    "tests/grade.py": GRADE_PY,
    "solution/solve.sh": SOLVE_SH,
}


def new_task(path: str | Path) -> Path:
    """Write the example task at `path` (which must not exist or must be empty)."""
    root = Path(path)
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"{root} already exists and is not empty")
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", root.resolve().name).strip("-") or "my-task"
    for rel, text in FILES.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text.format(name=name) if rel == "task.toml" else text, encoding="utf-8")
        if rel.endswith(".sh"):
            f.chmod(0o755)
    return root
