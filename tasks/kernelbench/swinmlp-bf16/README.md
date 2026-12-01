# SwinMLP BF16 optimization

Task ID: `kernelbench/swinmlp-bf16`. Optimize the full, fixed Level 3 #29 workload
from [KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified),
commit `3fdf6fec7372a4d0cb682635f00e7bdcbc55d50e`. The pinned reference and license
are included; source hashes are in `UPSTREAM.json`. The starter is exactly that
reference with `Model` renamed to `ModelNew`. No published optimized solution is
included in this task.

The input is BF16 `[10, 3, 224, 224]`, and the output is BF16 `[10, 1000]`.
The architecture has depths `[2, 2, 6, 2]`, stage widths `[96, 192, 384, 768]`,
and window size 7. Each agent has a
CPU workspace and its own H100 SXM judge. Partial PyTorch replacement with custom
CUDA/Triton is allowed; there is no single-kernel requirement.

## Protocol

The task uses **forum-swinmlp-bf16-v1**, not the published H200 leaderboard protocol.

| Item | Rule |
| --- | --- |
| Score | Same-run BF16 reference median latency / candidate median latency; higher is better, no cap, invalid = 0 |
| Harness reward | `score / (1 + score)`; use raw speedup/latency for scaling plots |
| Initialization | Two independently initialized reference weight sets; candidate receives each with strict state-dict loading |
| Precision | BF16 parameters and inputs; both models in eval mode under no_grad; TF32 allowed for FP32 operations, BF16 reduced-precision reduction allowed, cuDNN benchmark off |
| Correctness | Four original distribution families plus normal, zero, and nearly constant inputs; a fresh random challenge per weight set |
| Error thresholds | Elementwise atol = rtol = 0.01, plus relative L2 <= 0.01; finite output with exact shape/dtype |
| Timing | Five warmups; 20 CUDA-event measurements per implementation, alternating order and cycling three inputs |
| Timed path | Every timed output checked outside timing; additional check after profiling/memory measurement; input/state mutation rejected |
| Evidence | Raw timings, kernel counts/top GPU durations, incremental peak allocated memory, software/device versions, candidate hash; standalone judge additionally exports both Chrome traces |
| Candidate scope | Self-contained `ModelNew`; unchanged operators allowed; no reference dispatch, prebuilt SwinMLP, torch.compile, graph capture, cached answers, or timing/precision changes |

Only compilation and image-independent preparation may be excluded from forward.
Preserve the reference's named state layout. Packed weight buffers should be
nonpersistent and derived from the loaded weights. Both weight sets are checked;
timing uses the second checked set. Fresh challenge seeds are retained in the
result for diagnosis. Model construction occurs before timing, and all
input-dependent computation and output allocation stay inside forward.

The four distribution families are generated with the same transforms as upstream;
the original `29_hidden.py` is retained in `tests/upstream` for provenance. The
task's worker implements the expanded checks directly. The extra relative error,
weight, state, and timed-path checks are deliberate protocol changes. Changing
the architecture, tolerance, timing settings, hardware, or allowed techniques
requires a new protocol version before comparing campaigns.

Incremental memory is the peak allocated bytes above the allocation at the start
of a forward call; both models are resident. It measures extra forward storage,
not the paper's separate-model total peak memory metric. It does not affect score.

The pristine judge files are outside the agent's workspace, and each evaluation
runs in a fresh process with private compiler caches. The Python checker is not
a security sandbox for deliberately hostile code. Selected winners still need
source/trace review and repeated fresh-container regrading. Tiny gains can be
timing noise. The default inference baseline intentionally excludes torch.compile;
a compiled-reference comparison is useful separate calibration before a large
research campaign, without allowing compilation as an agent shortcut.

## Running

```bash
uv run --extra dev pytest -q tests/test_swinmlp_task.py tests/test_kernelbench_source.py
agentteams oracle tasks/kernelbench/swinmlp-bf16 --backend modal   # starter through the full contract on one H100
```

The grader templates live in `tasks/kernelbench/_swinmlp/`. The agent calls `/app/submit.sh`, which
snapshots each attempt and keeps the highest valid score at `/app/best/solution.py`.

The starter passes the judge on H100 with exact outputs on all 16 correctness cases and all 20 timed
calls, at a speedup of 0.994 against the reference (307 kernels each). Fresh-judge probes reject zero
output, cached output and input mutation.
