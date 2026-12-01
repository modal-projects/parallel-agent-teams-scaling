"""CPU-only protocol helpers. Changes require regenerating both task bundles."""
import ast
import math

# v2 (2026-09-13): the kda timed loop refills the input tensors in place with fresh content
# before every sample and checks every timed output. Scores are comparable within a version.
# v2.1 (2026-10-24): the authenticity trace starts with a marker kernel that is dropped from the
# names, and an empty trace is retried once (see worker.trace_call). Timing and every check are
# v2's, so scores agree with v2 within re-run noise; only a submission that v2's trace voided can
# now be valid.
PROTOCOL = "forum-kernelbench-v2.1"
# torch.cuda._sleep's kernel (ATen/cuda/Sleep.cu, torch 2.7 on the judge), matched exactly
TRACE_MARKER = "at::cuda::(anonymous namespace)::spin_kernel(long)"


def score_latencies(latencies_us):
    if not latencies_us or any(not math.isfinite(x) or x <= 0 for x in latencies_us):
        raise ValueError("All shape latencies must be finite and positive")
    mean_us = math.exp(sum(math.log(x) for x in latencies_us) / len(latencies_us))
    return 1000.0 / mean_us, mean_us


def trace_kernels(trace):
    """Every CUDA kernel event of a chrome trace, in trace order (memory copies and CPU ops excluded)."""
    return [e for e in trace.get("traceEvents", []) if e.get("cat") == "kernel" and e.get("ph") == "X"]


def marker_index(events):
    """Position of the marker: the earliest kernel event, if it carries the marker's exact name."""
    if events:
        first = min(range(len(events)), key=lambda i: events[i].get("ts", 0))
        if events[first].get("name") == TRACE_MARKER:
            return first
    return None


def kernel_names(trace):
    """The submission's kernels. Only one event is dropped, and only as the earliest kernel, so a
    submission kernel that carries the marker's name, or any part of it, still counts."""
    events = trace_kernels(trace)
    skip = marker_index(events)
    names = [e.get("name", "") for i, e in enumerate(events) if i != skip]
    if not names:
        raise ValueError("No CUDA kernel trace: cannot verify kernel authenticity")
    return names


def check_imports(code, mega):
    # This is an accidental-rule-violation check, not an adversarial Python sandbox.
    banned = {"reference", "baseline", "fla", "flash_mla", "vllm", "sglang",
              "transformers", "bitsandbytes", "torchao", "marlin", "exllama", "awq", "gptq"}
    tree = ast.parse(code)
    for node in ast.walk(tree):
        modules = []
        if isinstance(node, ast.Import):
            modules = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules = [node.module]
        if any(m.split(".")[0] in banned for m in modules):
            raise ValueError(f"Forbidden reference/prebuilt implementation import: {modules}")
        if mega and isinstance(node, ast.Attribute) and node.attr in {
            "CUDAGraph", "graph", "make_graphed_callables", "compile", "capture_begin"
        }:
            raise ValueError(f"Mega forbids graph capture and compile: {node.attr}")
