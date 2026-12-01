# KernelBench H100 tasks

Three GPU-kernel optimization tasks. The agent works in a CPU-only workspace and submits to its own H100
judge.

| Task ID | Workload | Starter | Score |
| --- | --- | --- | --- |
| `kernelbench/kda-chunk-forward` | KDA (Kimi Delta Attention) forward over the four upstream H100 shapes; multi-kernel implementations allowed | A simple sequential Triton recurrence | forward calls/ms = `1000 / geomean(latency_us)` |
| `kernelbench/mega-kimi-linear-decode` | The whole four-layer Kimi-Linear decode step as ONE GPU kernel per token; contexts 2K/8K/16K | The reference parameter layout with an unimplemented `step` | tokens/ms = `1000 / geomean(latency_us)` |
| `kernelbench/swinmlp-bf16` | KernelBench-Verified Level 3 #29: full 12-block SwinMLP, batch 10, 224×224, BF16 | The PyTorch reference; replace any subset of operators | speedup over the reference, same run ([details](swinmlp-bf16/README.md)) |

KDA and Mega are research ports of upstream commit `19febd851b10541756e00a82590a5ce3e78a080a`; SwinMLP is
pinned to `facebookresearch/kernel_bench_verified`. Source files and their SHA-256 hashes are in each task's
`UPSTREAM.json`, with the upstream MIT licenses. No published agent solutions are included.

Scores are uncapped and invalid submissions score 0. The harness reward is `score / (1 + score)`; plot the
raw score. Compare methods within a task, not across tasks. These protocols differ from the public
KernelBench leaderboards (stricter checks, H100 SXM), so do not present the scores as leaderboard speedups.

## Where the GPU goes

```
agent (4 CPU, 16 GB) --submit.sh: solution.py--> H100 judge (8 CPU, 64 GB, 1 x H100 SXM)
                                                   compile -> correctness -> profile -> timing
                     <--score + diagnostics-------
best valid solution kept at /app/best/solution.py, regraded when the agent finishes
```

Each agent keeps one judge for its whole run, so a team of 10 holds 10 H100s. Evaluations within one judge
run one at a time. The judge and agent share one CUDA image (PyTorch 2.7.0, CUDA 12.8, bundled Triton,
CUTLASS 3.9.2 headers).

The tasks request `gpu_type = "H100!"`. On Modal the `!` pins the exact type; a plain `H100` request can be
served by an H200. The judge also checks the card and voids an evaluation on anything but an H100 SXM, so an
upgraded GPU never contributes a score.

## Submission and grading

1. The agent edits `/app/solution.py` and runs `/app/submit.sh`.
2. The helper snapshots the code to `/logs/agent/runs/<uuid>.py` and posts it to the judge. Only this one
   file crosses to the judge.
3. The judge runs each submission in a fresh process and work directory with pristine task files and private
   compiler caches: hardware check, the unmodified upstream `check.py` (KDA, Mega), the added checks, the
   profiler, then the timing sweep.
4. The agent gets valid/invalid, the score, per-shape latencies, kernel counts and names, and errors.
5. A valid improvement is copied to `/app/best/solution.py`. When the agent finishes, the harness regrades
   that file in a new evaluation process.

| Rule | KDA | Mega |
| --- | --- | --- |
| Correctness | Upstream check, plus all four shapes on three independent input seeds: cosine ≥ 0.98 and relative L2 ≤ 0.05 | Upstream check, plus all three contexts and four seeds over two reference-fed steps; every layer's state and the new cache rows at cosine ≥ 0.98 |
| Launch evidence | At least one CUDA compute kernel | Exactly one CUDA compute kernel per profiled step; explicit graph capture and compile rejected |
| Timing | 5 warmups, median of 20 CUDA-event samples per shape. Before each sample the inputs are refilled in place with fresh random content; every sample's output is checked after the sweep | 3 warmup steps, median of 5 wall-clock decode trials per shape, divided by tokens |

Protocol versions: the grader here is `forum-kernelbench-v2.1` (KDA, Mega) and `forum-swinmlp-bf16-v2`.
v2.1 adds a marker kernel to the untimed profiler trace (the profiler sometimes dropped the first kernel
record, which voided valid single-kernel submissions) and a tamper check that voids any submission that
replaces a judge function (profiler, trace export, file I/O, timers, the check functions). Compare scores
only within one protocol version.

## Known grader limitation (Mega)

Mega's timed decode steps are checked only for finiteness. A submission can run real kernels on the checked
and profiled steps and skip the work on the timed ones; one agent did exactly that and scored ~900× the
honest best. Screen Mega results before using them: an honest decode step takes hundreds of microseconds, so
treat `median_us` below 100 (or a score above 10) as invalid. A fix would check every timed trial's output
and state against the reference after the sweep, as KDA does.

More generally, agents probe graders empirically and read whatever grader code they can reach, and a team
channel spreads a grader exploit as fast as a real finding. Screen every pool for physically impossible
scores before computing statistics.

## Running

```bash
uv run --extra dev pytest -q tests/test_kernelbench_source.py               # CPU-only contract tests
agentteams oracle tasks/kernelbench/kda-chunk-forward --backend modal     # the starter through one H100 judge
```

Mega's oracle fails on purpose: its starter has no fused implementation.

The task bundles are self-contained (Modal's Docker build context is each task's `environment/`). `_shared/`
holds the grader, client and image templates that the KDA and Mega bundles copy, and `_swinmlp/` holds
SwinMLP's grader. Keep the copies byte-identical; `tests/test_kernelbench_source.py` checks it.
