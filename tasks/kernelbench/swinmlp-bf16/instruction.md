Optimize the full SwinMLP forward pass from KernelBench-Verified Level 3,
problem 29, on one NVIDIA H100 SXM (SM90, 80 GB), using BF16 inputs and weights.
The workload is batch 10, RGB 224x224 images, the reference's default architecture
(12 blocks, depths [2,2,6,2], widths [96,192,384,768], window size 7), and 1000
output classes. Read /app/problem/reference.py for the exact math and state layout.

The supplied /app/solution.py is a correct, unoptimized starter. Implement
ModelNew with the same constructor arguments and named parameters/persistent
buffers as the reference Model. The judge calls load_state_dict(..., strict=True)
with independent reference weights, converts both models to CUDA BF16, sets eval
mode, and runs under no_grad. Preserve arbitrary weight values; constructor seeds
are not part of the problem. Use nonpersistent buffers for any packed-weight cache.
Only preparation independent of the input image may happen outside forward.

Replace any subset of operators with custom CUDA or Triton kernels; unchanged
PyTorch operators and multiple GPU kernels per forward are allowed. Keep this as
one self-contained Python file, including any inline CUDA source. Do not import
the reference, prebuilt SwinMLP models, or unsubmitted files. torch.compile and
CUDA graph capture are excluded from candidate submissions. Do not change global
precision/timing functions, cache answers, depend on test values, alter model
weights during forward, or mutate the input. All input-dependent work and output
allocation must remain inside forward. Output must be a BF16 tensor of shape
(10, 1000), matching the reference semantics, including intermediate BF16 rounding.

Your workspace has CPU, CUDA headers/compiler, PyTorch 2.7.0, Triton, and CUTLASS
3.9.2 C++ headers at /opt/cutlass. The separate judge has the H100; local CUDA
execution will fail. Python CuTe DSL is not installed. Edit /app/solution.py and
run `/app/submit.sh` (or `/app/submit.sh /app/candidate.py`) for GPU compilation,
correctness, profiling, and timing. Only that file crosses into the judge.

Correctness uses the original, x3, x0.01, and negated input distributions, plus
mixed-sign, zero, and nearly constant inputs, independent weight initializations,
and fresh random challenges. It requires finite BF16 output, elementwise
allclose(atol=0.01, rtol=0.01), and relative L2 error <= 0.01. Inputs and persistent
model state must remain unchanged. Every timed trial runs on its own fresh random
input whose reference output is taken before the timing sweep; every timed output is
checked against it, so a remembered output is never correct. A fresh challenge runs
after profiling/timing.

Score = BF16 PyTorch baseline median latency / candidate median latency.
Higher is better: the starter is approximately 1, with no artificial score cap;
invalid submissions score 0. Baseline and candidate run on the same GPU with
identical precision settings, five warmups, and 20 CUDA-event timings each,
alternating their order. Both permit TF32 for any FP32 matmul/convolution;
BF16 reduced-precision reduction is enabled and cuDNN autotuning is disabled.
Compilation is outside timing. The raw speedup and microsecond latencies are
the research metrics; the generic harness reward is score/(1+score).

Feedback includes correctness errors, individual timing samples, baseline and
candidate medians, kernel counts and the top kernels by GPU duration, incremental
peak allocated memory, and hardware/software details. Raw profiler traces live
in the judge; standalone fresh-judge regrading exports them for audit. The normal
harness retains the structured metrics and kernel summaries. This protocol is forum-swinmlp-bf16-v2,
not the public H200 leaderboard protocol. Tiny timing differences need repeated
confirmation; final selected winners also require a source/trace audit.

Every attempt is snapshotted under /logs/agent/runs and logged in
/logs/agent/submissions.jsonl. The submit helper automatically preserves the
highest-scoring valid candidate at /app/best/solution.py for final regrading.
Submit the starter first to establish a valid artifact, then keep iterating
within your time budget. Never replace the best artifact manually.
