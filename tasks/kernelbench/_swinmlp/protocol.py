"""CPU helpers for the SwinMLP BF16 task. This is not a hostile-code sandbox."""
import ast
import math

# v2 (2026-09-13): every timed trial runs on its own fresh input, reference outputs taken before
# the sweep (v1 cycled three fixed inputs). Scores are comparable within a version.
PROTOCOL = "forum-swinmlp-bf16-v2"


def check_submission(code):
    tree = ast.parse(code)
    banned = {"reference", "baseline", "problem", "timm", "transformers"}
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise ValueError("Only the submitted file crosses; relative imports are forbidden")
            modules = [node.module or ""]
        if any(part in banned for module in modules for part in module.split(".")):
            raise ValueError(f"Reference/prebuilt model import is forbidden: {modules}")
        if isinstance(node, ast.Attribute) and node.attr in {
            "compile", "CUDAGraph", "make_graphed_callables", "capture_begin", "graph"
        }:
            raise ValueError(f"Compiler/graph shortcuts are outside this kernel task: {node.attr}")


def score_metrics(metrics):
    if metrics.get("protocol") != PROTOCOL or metrics.get("correctness", {}).get("passed") is not True:
        raise ValueError("Missing successful correctness result")
    baseline, candidate = metrics["baseline_median_us"], metrics["candidate_median_us"]
    for value in (baseline, candidate):
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Timings must be finite and positive")
    if metrics.get("candidate_kernel_count", 0) < 1:
        raise ValueError("No CUDA compute kernel was observed")
    score = baseline / candidate
    if not math.isfinite(score) or score <= 0:
        raise ValueError("Invalid speedup")
    return score
