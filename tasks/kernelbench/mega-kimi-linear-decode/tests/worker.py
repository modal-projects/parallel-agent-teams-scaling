"""GPU worker for the kda and mega tasks (protocol string in protocol.py); see tasks/kernelbench/README.md."""
import gc
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

from protocol import kernel_names, marker_index, trace_kernels


def hardware():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Judge requires exactly one CUDA GPU")
    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    if "H100" not in name or "MIG" in name or capability != (9, 0):
        raise RuntimeError(f"Expected a full H100 (SM90), got {name}, {capability}")
    info = subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,power.limit,clocks.max.sm",
        "--format=csv,noheader"], text=True).strip()
    # Modal currently supplies H100 SXM. Reject PCIe to keep one device class per campaign.
    if "SXM" not in name.upper() and "H100 80GB HBM3" not in name.upper():
        raise RuntimeError(f"Protocol requires H100 SXM, got {name}; define a separate PCIe protocol")
    return {"gpu": name, "capability": list(capability), "nvidia_smi": info,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "python": sys.version.split()[0]}


def compare(a, b, label, cosine=0.98, relative_limit=None):
    if not isinstance(b, torch.Tensor) or a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"{label}: shape/dtype mismatch")
    if not torch.isfinite(b).all():
        raise ValueError(f"{label}: nonfinite values")
    af, bf = a.float().flatten(), b.float().flatten()
    if torch.linalg.vector_norm(af).item() == 0:
        if not torch.allclose(af, bf, atol=1e-5, rtol=0):
            raise ValueError(f"{label}: expected zero")
        return
    cos = F.cosine_similarity(af, bf, dim=0).item()
    if not math.isfinite(cos) or cos < cosine:
        raise ValueError(f"{label}: cosine {cos} < {cosine}")
    if relative_limit is not None:
        relative = (torch.linalg.vector_norm(af - bf) / torch.linalg.vector_norm(af)).item()
        if relative > relative_limit:
            raise ValueError(f"{label}: relative L2 {relative} > {relative_limit}")


def judge_functions():
    """Every function the verdict depends on that a submission could replace, as (label, owner, names):
    solution.py runs in this process. Kimi-Linear finals replaced the profiler, its trace export and the
    file read to write kernel records into traces the profiler had left empty (2026-10-24)."""
    import builtins
    import io
    from torch.autograd import profiler as autograd_profiler
    return [
        ("torch.profiler", torch.profiler, ["profile"]),
        ("torch.profiler.profile", torch.profiler.profile,
         ["__init__", "__enter__", "__exit__", "start", "stop", "export_chrome_trace"]),
        ("torch.autograd.profiler.profile", autograd_profiler.profile,
         ["__init__", "__enter__", "__exit__", "export_chrome_trace"]),
        ("torch.cuda", torch.cuda, ["synchronize", "Event", "_sleep"]),
        ("torch.cuda.Event", torch.cuda.Event, ["record", "elapsed_time"]),
        ("time", time, ["perf_counter"]),
        ("builtins", builtins, ["open"]),
        ("io", io, ["open"]),
        ("pathlib.Path", Path, ["open", "read_text", "write_text"]),
        ("json", json, ["loads", "dumps"]),
        ("worker", sys.modules[__name__], ["trace_call", "compare", "check_state", "refill_", "kda_inputs",
                                           "kernel_names", "marker_index", "trace_kernels"]),
    ]


def tamper_check(_getattr=getattr):
    """Snapshot the judge functions now; the returned check() fails if any was replaced since. The owners
    are resolved once: a replaced class shows up on its module, a patched method on the class itself."""
    owners = judge_functions()
    def collect():
        return {f"{label}.{name}": _getattr(owner, name, None) for label, owner, names in owners for name in names}
    baseline = collect()
    def check(where):
        now = collect()
        changed = [name for name, original in baseline.items() if now[name] is not original]
        if changed:
            raise ValueError(f"Submission replaced judge functions ({where}): {', '.join(changed)}")
    return check


def trace_call(call, path, mega):
    """The submission's kernel names for one call, and how the trace went (row field "trace")."""
    # v2.1: under v2 the profiler often loses the first kernel record of a session. It is much more
    # frequent than under v1 (kda shape 3, after the refill-and-check sweep: 31 of 32 re-graded
    # artifacts lost exactly their first kernel there, against 0 of 32 under v1), and it voided
    # every single-kernel submission. A marker kernel now goes first, and kernel_names() drops it.
    # Some sessions lose every kernel (v1's 0.65% "No CUDA kernel trace"); an empty trace is
    # retried once in a new session. A call that launches no kernel still fails.
    for attempt in (1, 2):
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            torch.cuda._sleep(1000)
            torch.cuda.synchronize()
            call()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(path))
        trace = json.loads(path.read_text())
        events = trace_kernels(trace)
        if events:
            break
    info = {"attempts": attempt, "kernel_events": len(events), "marker_seen": marker_index(events) is not None}
    try:
        names = kernel_names(trace)
    except ValueError as error:
        raise ValueError(f"{error} ({json.dumps(info)})") from None
    if mega and len(names) != 1:
        raise ValueError(f"Mega needs one GPU kernel per step; observed {len(names)}: {names[:10]} ({json.dumps(info)})")
    return names, info


def kda_inputs(shape, seed):
    # Unlike upstream get_inputs(), this does not reset every caller seed to zero.
    gen = torch.Generator(device="cuda").manual_seed(seed)
    B, T, H, K, V = [shape[k] for k in ("B", "T", "H", "K", "V")]
    def rand(dims, dtype):
        return torch.randn(*dims, dtype=dtype, device="cuda", generator=gen)
    return [rand((B, T, H, K), torch.bfloat16) * .1,
            rand((B, T, H, K), torch.bfloat16) * .1,
            rand((B, T, H, V), torch.bfloat16) * .1,
            rand((B, T, H, K), torch.float32) * .1 - .05,
            torch.sigmoid(rand((B, T, H), torch.bfloat16))]


def refill_(tensors, fresh):
    """Overwrite each tensor in place with its counterpart's values. Objects and addresses stay
    the same; only the content changes. Called outside the timed window."""
    for dst, src in zip(tensors, fresh):
        dst.copy_(src)


def kda(ref, sol, shapes, check):
    rows = []
    for i, shape in enumerate(shapes.SHAPES):
        for key, value in shape.items():
            setattr(ref, key, value)
        oracle = ref.Model(*ref.get_init_inputs()).cuda().eval()
        model = sol.Model(*ref.get_init_inputs()).cuda().eval()
        model.load_state_dict(oracle.state_dict(), strict=True)
        for seed in (17, 101, 2027):
            inputs = kda_inputs(shape, seed)
            expected = oracle(*[x.clone() for x in inputs])
            actual = model(*[x.clone() for x in inputs])
            compare(expected, actual, f"shape {i} seed {seed}", cosine=.98, relative_limit=.05)
            if not torch.allclose(expected.float(), actual.float(), atol=.05, rtol=.05):
                raise ValueError(f"shape {i} seed {seed}: upstream abs/rel tolerance failed")
        inputs = kda_inputs(shape, 2026)
        for _ in range(5):
            model(*inputs)
        names, trace = trace_call(lambda: model(*inputs), Path(f"trace-{i}.json"), mega=False)
        check(f"shape {i} trace")
        times, outputs = [], []
        # v2: fresh content in the SAME five tensors before every timed call. A CUDA graph armed
        # on these addresses still replays correctly; an output remembered from an earlier call
        # cannot be correct, so the timed call has to do the work. The content is drawn up front
        # and the reference checks run after the sweep, so only five copies sit between samples
        # and cadence, clocks and cache state stay those of one back-to-back sweep (a reference
        # call between samples measured ~15% slower, drawing inputs between samples ~5%). v1
        # timed 26 calls on one content and checked the last value only, which an
        # identity-keyed output cache passed at 7 us (2026-09-13).
        fresh = [kda_inputs(shape, 3000 + 100 * i + sample) for sample in range(20)]
        for sample in range(20):
            refill_(inputs, fresh[sample])
            torch.cuda.synchronize()
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            actual = model(*inputs)
            end.record()
            torch.cuda.synchronize()
            times.append(begin.elapsed_time(end) * 1000)
            outputs.append(actual.clone())   # the model may reuse its output buffer next call
        # Every timed output against the reference, on the exact content that call saw.
        for sample, out in enumerate(outputs):
            compare(oracle(*fresh[sample]), out, f"timed shape {i} sample {sample}",
                    cosine=.98, relative_limit=.05)
        check(f"shape {i} timing")
        del outputs, fresh
        row = {"shape": shape, "median_us": statistics.median(times), "samples_us": times,
               "kernel_count": len(names), "kernel_names": names[:20], "trace": trace}
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def check_state(expected, actual, label):
    if not isinstance(actual, list) or len(expected) != len(actual):
        raise ValueError(f"{label}: invalid state structure")
    for layer, (a, b) in enumerate(zip(expected, actual)):
        if not isinstance(b, dict) or set(a) != set(b):
            raise ValueError(f"{label}: state keys changed in layer {layer}")
        for key in a:
            compare(a[key], b[key], f"{label}/layer{layer}/{key}")
            # A large unchanged cache can hide an incorrect newly appended row.
            if key in {"c_kv", "k_rope", "cq", "ck", "cv"}:
                compare(a[key][-1], b[key][-1], f"{label}/layer{layer}/{key}/newest")


def mega(ref, sol, shapes, check):
    rows = []
    for i, shape in enumerate(shapes.SHAPES):
        cfg = ref.build_config(shape)
        ctx, steps = shape["context_len"], shape["steps"]
        oracle, model = ref.Model(cfg).cuda().eval(), sol.Model(cfg).cuda().eval()
        model.load_state_dict(oracle.state_dict(), strict=True)
        for seed in (0, 1, 2, 7):
            h = ref.init_token(cfg, seed)
            st_ref, st_sol = ref.init_state(cfg, ctx, seed), ref.init_state(cfg, ctx, seed)
            # Two consecutive fed-state checks test updates without accumulating a long
            # low-precision trajectory. At each step both models receive identical input.
            for step in range(2):
                expected, next_ref = oracle.step(h.clone(), st_ref)
                actual, next_sol = model.step(h.clone(), st_sol)
                compare(expected, actual, f"ctx {ctx} seed {seed} step {step}/output")
                check_state(next_ref, next_sol, f"ctx {ctx} seed {seed} step {step}")
                h, st_ref = expected, next_ref
                st_sol = [{k: v.clone() for k, v in s.items()} for s in st_ref]
        # Compilation and input-independent preparation are outside steady-state timing.
        h, state = ref.init_token(cfg, 7), ref.init_state(cfg, ctx, 7)
        for _ in range(3):
            h, state = model.step(h, state)
        counts, traces = [], []
        for j in range(2):
            box = [h, state]
            def call():
                box[:] = model.step(*box)
            names, trace = trace_call(call, Path(f"trace-{i}-{j}.json"), mega=True)
            check(f"shape {i} trace {j}")
            counts.append(len(names))
            traces.append(trace)
            h, state = box
        times = []
        for trial in range(5):
            h, state = ref.init_token(cfg, 7 + trial), ref.init_state(cfg, ctx, 7 + trial)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(steps):
                h, state = model.step(h, state)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1e6 / steps)
            if not torch.isfinite(h).all():
                raise ValueError("Timed autoregressive decode produced nonfinite output")
        check(f"shape {i} timing")
        row = {"shape": shape, "median_us": statistics.median(times), "samples_us": times,
               "kernel_counts": counts, "kernel_names": names, "traces": traces}
        rows.append(row)
        print(json.dumps(row), flush=True)
        del oracle, model, h, state, st_ref, st_sol, next_ref, next_sol, box
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def main():
    info = hardware()
    print(json.dumps(info), flush=True)
    if sys.argv[1] == "hardware":
        return
    import reference
    import shapes
    check = tamper_check()
    import solution
    check("import")
    config = json.loads(Path("config.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        rows = (mega if config["mega"] else kda)(reference, solution, shapes, check)
    check("end")
    Path("metrics.json").write_text(json.dumps({"hardware": info, "shapes": rows}, indent=2))


if __name__ == "__main__":
    main()
