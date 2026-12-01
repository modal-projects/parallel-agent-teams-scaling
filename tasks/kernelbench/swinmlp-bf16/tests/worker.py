"""Trusted, paired H100 measurement of the canonical Level 3 SwinMLP workload."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import secrets
import statistics
import subprocess
import sys

import torch

from protocol import PROTOCOL


def hardware():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Judge requires exactly one CUDA GPU")
    name, capability = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
    if "H100" not in name or "MIG" in name or capability != (9, 0):
        raise RuntimeError(f"Expected a full H100 SM90, got {name}, {capability}")
    if "SXM" not in name.upper() and "H100 80GB HBM3" not in name.upper():
        raise RuntimeError(f"Expected H100 SXM, got {name}")
    info = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,power.limit,clocks.max.sm",
        "--format=csv,noheader"], text=True).strip()
    return {"gpu": name, "capability": list(capability), "nvidia_smi": info,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "python": sys.version.split()[0]}


def configure_precision():
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False


def precision_state():
    return {"float32_matmul_precision": torch.get_float32_matmul_precision(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_input(shape, seed, variant):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    if variant == "normal":
        x = torch.randn(shape, generator=gen, device="cuda", dtype=torch.float32)
    else:
        x = torch.rand(shape, generator=gen, device="cuda", dtype=torch.float32)
        if variant in {"standard", "large", "small", "negated"}:
            x = x * {"standard": 1., "large": 3., "small": .01, "negated": -1.}[variant]
        elif variant == "zero":
            x.zero_()
        elif variant == "nearly_constant":
            x = .5 + (x - .5) * .01
        else:
            raise ValueError(f"Unknown input variant {variant}")
    return x.to(torch.bfloat16)


def compare(expected, actual, label, config):
    if not isinstance(actual, torch.Tensor) or actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError(f"{label}: output must match reference shape and BF16 dtype")
    if not torch.isfinite(expected).all():
        raise ValueError(f"{label}: reference contains nonfinite values")
    if not torch.isfinite(actual).all():
        raise ValueError(f"{label}: candidate contains nonfinite values")
    a, b = expected.float(), actual.float()
    rel = (torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(a).clamp_min(1e-12)).item()
    max_abs = (a - b).abs().max().item()
    if not torch.allclose(a, b, atol=config["atol"], rtol=config["rtol"]):
        raise ValueError(f"{label}: allclose failed; max_abs={max_abs:.6g}, relative_l2={rel:.6g}")
    if not math.isfinite(rel) or rel > config["relative_l2_limit"]:
        raise ValueError(f"{label}: relative L2 {rel:.6g} exceeds {config['relative_l2_limit']}")
    return {"max_abs_error": max_abs, "relative_l2_error": rel}


def assert_state(model, expected):
    actual = model.state_dict()
    if set(actual) != set(expected) or any(not torch.equal(actual[k], v) for k, v in expected.items()):
        raise ValueError("Candidate changed model parameters or persistent buffers during forward")


def candidate_call(model, x, policy):
    out = model(x)
    if precision_state() != policy:
        raise ValueError("Candidate changed global precision or cuDNN settings")
    return out


def check_models(ref, sol, config, policy, audit_seed):
    rows = []
    # Two independent parameter sets prevent dependence on constructor RNG or one weight sample.
    for weight_seed in config["weight_seeds"]:
        torch.manual_seed(weight_seed)
        oracle = ref.Model(*ref.get_init_inputs()).cuda().to(torch.bfloat16).eval()
        torch.manual_seed(weight_seed + 1)
        model = sol.ModelNew(*ref.get_init_inputs()).cuda().to(torch.bfloat16).eval()
        model.load_state_dict(oracle.state_dict(), strict=True)
        if precision_state() != policy:
            raise ValueError("Candidate import/constructor changed global precision settings")
        expected_state = {k: v.clone() for k, v in oracle.state_dict().items()}
        for index, variant in enumerate(config["correctness_variants"]):
            x = make_input(config["input_shape"], weight_seed + index * 193, variant)
            original = x.clone()
            expected = oracle(x).clone()
            actual = candidate_call(model, x, policy)
            errors = compare(expected, actual, f"weights {weight_seed}/{variant}", config)
            if not torch.equal(x, original):
                raise ValueError("Candidate mutated its input")
            rows.append({"weight_seed": weight_seed, "variant": variant, **errors})
        # A fresh challenge on each evaluation also exercises the warmed path after other inputs.
        x = make_input(config["input_shape"], audit_seed + weight_seed, "normal")
        original = x.clone()
        expected = oracle(x).clone()
        errors = compare(expected, candidate_call(model, x, policy), "fresh challenge", config)
        if not torch.equal(x, original):
            raise ValueError("Candidate mutated its input on the fresh challenge")
        assert_state(model, expected_state)
        rows.append({"weight_seed": weight_seed, "variant": "fresh_normal", **errors})
    # Retain only the last weight set for paired timing of the exact checked models.
    return oracle, model, rows, expected_state


def timed_call(call):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    out = call()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000., out


def profile(call, path):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        out = call()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    trace = json.loads(path.read_text())
    kernels = [e for e in trace.get("traceEvents", []) if e.get("cat") == "kernel" and e.get("ph") == "X"]
    if not kernels:
        raise ValueError("No CUDA compute kernel trace")
    totals = {}
    for event in kernels:
        # Full mangled/template names remain in the trace; keep submission feedback readable.
        row = totals.setdefault(event["name"], {"name": event["name"][:240], "count": 0, "total_us": 0.})
        row["count"] += 1
        row["total_us"] += event.get("dur", 0.)
    return out, len(kernels), sorted(totals.values(), key=lambda r: -r["total_us"])[:20]


def peak_extra_memory(call):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = call()
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before
    del out
    return extra


def evaluate(config, info):
    configure_precision()
    policy = precision_state()
    ref = load("reference.py", "swinmlp_reference")
    sol = load("solution.py", "swinmlp_candidate")
    if precision_state() != policy:
        raise ValueError("Candidate import changed global precision settings")
    audit_seed = secrets.randbits(31)
    with torch.no_grad():
        oracle, model, checks, expected_state = check_models(ref, sol, config, policy, audit_seed)
        # v2: every timed trial runs on its own never-seen input whose reference output is taken
        # BEFORE the sweep, so an output remembered from an earlier call is never correct and
        # nothing but the timed pairs happens inside the sweep (the loop below is v1's). Warmups
        # use separate tensors, so no timed input is seen before its trial. Graph capture is
        # excluded from this task, so fresh objects cost a candidate nothing. v1 cycled three
        # fixed inputs, which a cache keyed on them would have passed with the right values.
        variants = ("standard", "negated", "normal")
        warm = [make_input(config["input_shape"], audit_seed + i, v) for i, v in enumerate(variants)]
        for i in range(config["warmups"]):
            x = warm[i % len(warm)]
            oracle(x)
            candidate_call(model, x, policy)
        del warm
        trials = []
        for trial in range(config["timing_trials"]):
            x = make_input(config["input_shape"], audit_seed + 1000 + trial, variants[trial % len(variants)])
            trials.append((x, oracle(x).clone(), x.clone()))
        baseline_times, candidate_times = [], []
        for trial, (x, expected, original) in enumerate(trials):
            # Alternate order to limit thermal/order bias. Allocation and all input-dependent
            # work remain inside forward; correctness checks are outside event timing.
            calls = [("baseline", lambda: oracle(x)),
                     ("candidate", lambda: model(x))]
            if trial % 2:
                calls.reverse()
            for kind, call in calls:
                elapsed, out = timed_call(call)
                if precision_state() != policy:
                    raise ValueError("Precision settings changed during timing")
                compare(expected, out, f"timed {kind} trial {trial}", config)
                (baseline_times if kind == "baseline" else candidate_times).append(elapsed)
                del out
            if not torch.equal(x, original):
                raise ValueError("Input mutated during timing")
        inputs, expected = [t[0] for t in trials[:1]], [t[1] for t in trials[:1]]   # profiling/memory below
        del trials
        baseline_out, baseline_count, baseline_kernels = profile(lambda: oracle(inputs[0]), Path("trace-baseline.json"))
        compare(expected[0], baseline_out, "profiled baseline", config)
        del baseline_out
        candidate_out, candidate_count, candidate_kernels = profile(lambda: candidate_call(model, inputs[0], policy), Path("trace-candidate.json"))
        compare(expected[0], candidate_out, "profiled candidate", config)
        del candidate_out
        baseline_memory = peak_extra_memory(lambda: oracle(inputs[0]))
        candidate_memory = peak_extra_memory(lambda: candidate_call(model, inputs[0], policy))
        assert_state(model, expected_state)
        # Recheck after profiling/memory measurement, on a value that was not used for timing.
        fresh = make_input(config["input_shape"], audit_seed + 991, "large")
        original = fresh.clone()
        compare(oracle(fresh).clone(), candidate_call(model, fresh, policy), "post-timing challenge", config)
        if not torch.equal(fresh, original):
            raise ValueError("Input mutated after timing")
        assert_state(model, expected_state)
    return {"protocol": PROTOCOL, "hardware": info, "precision_policy": policy,
            "input_shape": config["input_shape"], "dtype": "bfloat16", "audit_seed": audit_seed,
            "candidate_sha256": hashlib.sha256(Path("solution.py").read_bytes()).hexdigest(),
            "correctness": {"passed": True, "cases": checks, "atol": config["atol"],
                            "rtol": config["rtol"], "relative_l2_limit": config["relative_l2_limit"],
                            "timed_outputs_checked": config["timing_trials"]},
            "baseline_median_us": statistics.median(baseline_times),
            "candidate_median_us": statistics.median(candidate_times),
            "baseline_samples_us": baseline_times, "candidate_samples_us": candidate_times,
            "baseline_kernel_count": baseline_count, "candidate_kernel_count": candidate_count,
            "baseline_top_kernels": baseline_kernels, "candidate_top_kernels": candidate_kernels,
            "baseline_peak_extra_bytes": baseline_memory, "candidate_peak_extra_bytes": candidate_memory}


def main():
    info = hardware()
    print(json.dumps(info), flush=True)
    if sys.argv[1] == "hardware":
        return
    config = json.loads(Path("config.json").read_text())
    metrics = evaluate(config, info)
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
