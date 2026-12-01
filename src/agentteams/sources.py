"""Per-benchmark settings: the deliverable path and how the verifier is built.

This is the whole per-benchmark surface; everything else in the harness is benchmark-agnostic. A
benchmark is the parent directory of a task (`tasks/<benchmark>/<task>`). Adding one is one entry in
SOURCES, usually with one of the three verifier shapes below. A task outside these benchmarks names its
shape in task.toml instead (`[task].verifier`: one of VERIFIER_SHAPES):

  shared judge   reuse the agent image and serve a small judge (services/verifier_shim.py) that runs the
                 task's own tests/test.sh on each submission. One grader per task serves both the agent's
                 self-checks during the run and the final grade. The default for a new benchmark.
  native judge   serve the benchmark's own grading server from its own image (EdgeBench).
  final only     no judge during the run; the final grade runs tests/test.sh once (MLS-Bench).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .task import Task, Verifier


@dataclass(frozen=True)
class Source:
    artifact: str                          # default deliverable path; a task may override it in task.toml
    make_verifier: Callable[[Task], Verifier]


def shared_judge(task: Task) -> Verifier:
    return Verifier(
        mode="shared",                          # shim runs tests/test.sh — the same grader as the final verdict
        port=8082,
        aliases=["judge"],
        image_context=None,                     # reuse the agent image (no separate judge image)
        dockerfile=None,
        serve_cmd=["python3", "/judge_shim.py"],
        serve_env={"PORT": "8082", "ARTIFACT_PATH": task.artifact},
        mounts=[],
        ready_url="http://127.0.0.1:8082/health",
    )


def edgebench_judge(task: Task) -> Verifier:
    # EdgeBench (ByteDance Seed) tasks ship two pre-built upstream images: the agent's work env and a
    # judge image carrying the hidden evaluator (/opt/evaluator). The verifier is the judge image plus
    # our sidecar server (tasks/edgebench/<task>/judge/), a port of SForge's judge server: async
    # /submit + /result, the official submission cooldown, a pristine workspace per evaluation, and
    # structured_json parsing. The judge image and eval settings are per TASK (task.toml
    # [verifier.env]), so the build context lives under the task dir and the image tag is per task.
    return Verifier(
        mode="native",
        port=8085,
        aliases=["judge"],
        image_context=str(task.root / "judge"),
        dockerfile=None,
        serve_cmd=["python3", "/judge/judge_server.py"],
        serve_env={
            "PORT": "8085",
            **{k: v for k, v in task.verifier_env.items() if k.startswith("EDGEBENCH_")},
        },
        mounts=[],
        ready_url="http://127.0.0.1:8085/health",
        image_tag=task.id.replace("/", "__"),
    )


def final_only(task: Task) -> Verifier:
    # No judge during the run: the agent self-checks with the benchmark's own scripts in its sandbox,
    # and the final grade re-runs the task's pristine tests/test.sh in a fresh verifier. The verifier
    # only needs to stay alive until then.
    return Verifier(
        mode="shared",                          # reuse the agent image (image_context=None)
        port=8084,
        aliases=[],                             # no judge alias — the agent never reaches it
        image_context=None,
        dockerfile=None,
        serve_cmd=["sleep", "infinity"],        # final_grade execs /tests/test.sh in it
        serve_env={},
        mounts=[],
        ready_url=None,
    )


# The shapes a task can name in task.toml. The native judge needs a benchmark-specific server, so only a
# benchmark entry below can use it.
VERIFIER_SHAPES: dict[str, Callable[[Task], Verifier]] = {
    "shared_judge": shared_judge,
    "final_only": final_only,
}

SOURCES: dict[str, Source] = {
    "edgebench": Source(
        # The crossing artifact is the last-submitted archive (submit.py keeps it fresh); the deliverable
        # proper may be a directory. The score of record comes from the judge's own durable history.
        artifact="/app/last_submission.tar.gz",
        make_verifier=edgebench_judge,
    ),
    "mlsbench": Source(
        # MLS-Bench tasks (Imbernoulli/MLS-Bench) are that repo's own rendered Harbor dirs, downloaded by
        # tasks/mlsbench/fetch.py (MLS-Bench publishes no license, so they are not stored here). Each task
        # overrides the artifact in task.toml with its ONE editable file; the fresh verifier recreates the
        # pristine image plus that file, which is exactly the state the edit-range guard in test.sh expects.
        artifact="/workspace/solution.py",
        make_verifier=final_only,
    ),
    "kernelbench": Source(
        # submit.py keeps the best valid kernel at the crossing path. The judge runs on a dedicated,
        # hardware-pinned GPU (task.toml [verifier.resources]).
        artifact="/app/best/solution.py",
        make_verifier=shared_judge,
    ),
    "topopt": Source(
        # Multi-scale topology optimisation (Chen, Liu, Wang & Kara 2025, doi:10.1007/s00366-025-02156-6):
        # the agent submits a density field; the judge runs the pristine FEM evaluator on the as-built design.
        artifact="/app/best/design.txt",
        make_verifier=shared_judge,
    ),
}
