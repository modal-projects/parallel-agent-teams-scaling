"""Download the two MLS-Bench tasks into this folder.

    python tasks/mlsbench/fetch.py

MLS-Bench (https://github.com/Imbernoulli/MLS-Bench) publishes no license, so this repository does not store
its files. This script downloads the two tasks the paper uses, at one fixed commit of MLS-Bench, in the form
MLS-Bench's own Harbor adapter renders them (harbor/tasks/mls-bench__<task>/). It then makes the four changes
the harness needs:

    task.toml                         the task id, the one graded file, the paper's 12-hour budget, the verifier's size
    environment/Dockerfile            the base image by digest, plus the lines in _harness/Dockerfile.tail
    environment/docker-compose.yaml   written for this repository (_harness/)
    resume_prompt.md                  written for this repository (_harness/<task>/)

Last, it checks every file against files.sha256, so each task is byte for byte the one the paper ran. A task
that is already here and passes that check is left alone; --force downloads it again.

Needs git 2.25 or newer and access to github.com. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

UPSTREAM = "https://github.com/Imbernoulli/MLS-Bench.git"
COMMIT = "cfd57a7e0139c72753e32e31bca593719b098717"  # 2026-08-14: the commit the paper's tasks were copied at
HERE = Path(__file__).resolve().parent
HARNESS = HERE / "_harness"

# task -> the Docker Hub image its Dockerfile starts from, and the one file the agent may edit. The image is
# pinned by digest: `latest` moves, and the grader compares the agent's files with hashes of this exact image.
TASKS = {
    "ml-active-learning": {
        "image": "bohanlyu2022/mlsbench-harbor-badge",
        "digest": "sha256:ead9557c7afd3255aa031d48ee57ba82a0397658a793efa501f50f38916ec995",
        "artifact": "/workspace/badge/query_strategies/custom_sampling.py",
    },
    "mlsys-moe-load-balance": {
        "image": "bohanlyu2022/mlsbench-harbor-eplb",
        "digest": "sha256:f9694ad16a13f28bb764acc43c4757f2c907b067e78fce607b48eec26b2381a3",
        "artifact": "/workspace/eplb/custom_eplb.py",
    },
}

# The changes to MLS-Bench's task.toml: (the line there, the lines here). {task} and {artifact} are per task.
TASK_TOML = [
    (
        'name = "mls-bench/{task}"\n',
        'name = "mlsbench/{task}"\n'
        "# The ONE file inside the editable surface. It is the only thing that crosses to the\n"
        "# fresh verifier sandbox (final_grade cp_in), which recreates pristine-image + this file —\n"
        "# exactly the state the edit-range guard in tests/test.sh expects to diff.\n"
        'artifact = "{artifact}"\n',
    ),
    (
        "timeout_sec = 18000\n",
        "# 12h (43200), NOT MLS-Bench's official 5h. Deliberate: this suite is being run head-to-head with\n"
        "# the 12h EdgeBench tasks, and a differing horizon would confound budget with task in the\n"
        "# forum-vs-solo comparison. The cost is that these scores are NOT comparable to the published\n"
        "# MLS-Bench-Lite leaderboard (whose every number is at 5h). Set back to 18000 for a leaderboard run.\n"
        "timeout_sec = 43200\n",
    ),
    (
        "allow_internet = true\n",
        "allow_internet = true          # Harbor-format field, not read by agentteams: sandboxes are offline"
        " unless agent.internet is set\n"
        "\n"
        "[verifier.resources]             # what the paper's runs used\n"
        "cpus = 4\n"
        "memory_mb = 8192\n",
    ),
]


def download(into: Path) -> Path:
    """Check out COMMIT with only the two task folders in it. Returns the folder that holds them."""

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(into), *args], check=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})

    subprocess.run(["git", "init", "--quiet", str(into)], check=True)
    git("remote", "add", "origin", UPSTREAM)
    git("sparse-checkout", "set", "--no-cone", *(f"/harbor/tasks/mls-bench__{task}/" for task in TASKS))
    git("fetch", "--quiet", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
    git("checkout", "--quiet", "FETCH_HEAD")
    return into / "harbor" / "tasks"


def swap(text: str, old: str, new: str, where: Path) -> str:
    """`text` with its one `old` replaced by `new`. Anything but exactly one match is an error."""
    if text.count(old) != 1:
        sys.exit(f"{where}: expected exactly one {old.strip()!r}. This is not the file the script was written for.")
    return text.replace(old, new)


def build(task: str, rendered: Path, dest: Path) -> None:
    """Copy MLS-Bench's rendered task to `dest`, then make the harness's four changes."""
    info = TASKS[task]
    shutil.copytree(rendered, dest)

    toml = dest / "task.toml"
    text = toml.read_text(encoding="utf-8")
    for old, new in TASK_TOML:
        text = swap(text, old.format(task=task), new.format(task=task, **info), toml)
    toml.write_text(text, encoding="utf-8", newline="\n")

    dockerfile = dest / "environment" / "Dockerfile"
    text = dockerfile.read_text(encoding="utf-8")
    text = swap(text, f"FROM {info['image']}:latest\n", f"FROM {info['image']}@{info['digest']}\n", dockerfile)
    text += (HARNESS / "Dockerfile.tail").read_text(encoding="utf-8")
    dockerfile.write_text(text, encoding="utf-8", newline="\n")

    shutil.copy(HARNESS / "docker-compose.yaml", dest / "environment" / "docker-compose.yaml")
    shutil.copy(HARNESS / task / "resume_prompt.md", dest / "resume_prompt.md")


def problems(task: str, root: Path = HERE) -> list[str]:
    """What differs between `root/<task>/` and files.sha256. Empty when the task is intact."""
    want: dict[str, tuple[str, bool]] = {}
    for line in (HERE / "files.sha256").read_text(encoding="utf-8").splitlines():
        digest, executable, name = line.split(" ", 2)
        if name.startswith(task + "/"):
            want[name] = (digest, executable == "x")
    have = {
        p.relative_to(root).as_posix()
        for p in (root / task).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
    }
    out = [f"missing: {n}" for n in sorted(want.keys() - have)]
    out += [f"not in files.sha256: {n}" for n in sorted(have - want.keys())]
    for name in sorted(want.keys() & have):
        digest, executable = want[name]
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            out.append(f"changed: {name}")
        elif os.name == "posix" and os.access(root / name, os.X_OK) != executable:
            out.append(f"executable bit: {name}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Download the two MLS-Bench tasks into tasks/mlsbench/.")
    ap.add_argument("--force", action="store_true", help="download a task again even when it is already here")
    args = ap.parse_args()

    todo = []
    for task in TASKS:
        if (HERE / task).exists() and not args.force:
            bad = problems(task)
            if bad:
                sys.exit(f"{HERE / task} differs from files.sha256 in {len(bad)} file(s), for example:\n  {bad[0]}\n"
                         "Delete the folder, or pass --force to download it again.")
            print(f"{task}: already here, every file matches files.sha256")
        else:
            todo.append(task)
    if not todo:
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        print(f"downloading from {UPSTREAM} at commit {COMMIT[:12]}")
        rendered = download(Path(tmp) / "MLS-Bench")
        built = Path(tmp) / "built"
        for task in todo:  # build and check both before either is put in place
            build(task, rendered / f"mls-bench__{task}", built / task)
            bad = problems(task, built)
            if bad:
                sys.exit(f"{task}: the result differs from files.sha256 in {len(bad)} file(s), for example:\n"
                         f"  {bad[0]}\nNothing was written.")
        for task in todo:
            shutil.rmtree(HERE / task, ignore_errors=True)
            shutil.move(built / task, HERE / task)
            print(f"{task}: written to {HERE / task}, every file matches files.sha256")
    return 0


if __name__ == "__main__":
    sys.exit(main())
