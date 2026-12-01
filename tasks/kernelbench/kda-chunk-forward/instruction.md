Optimize Kimi Delta Attention chunk forward. A deliberately simple sequential Triton starter is supplied; multi-kernel custom implementations are allowed.

Target: one full NVIDIA H100 SXM (SM90, 80 GB). Read /app/problem/reference.py,
/app/problem/shapes.py, and /app/problem/PROMPT.txt for the math and interfaces.
This instruction overrides the upstream prompt's hardware and grading instructions.
The Mega prompt mentions SM120; this task targets SM90. For KDA, g is raw
per-token log-decay: the reference performs its within-chunk cumulative sum.

Edit /app/solution.py, then run `/app/submit.sh` (or `/app/submit.sh /app/candidate.py`).
Your workspace has CPU, CUDA headers/compiler, PyTorch, Triton, and CUTLASS C++
headers at /opt/cutlass; the separate judge has the H100. Local CUDA execution
will fail. Submit to compile, check, profile, and time on the GPU. Python CuTe DSL
is not installed. Only the submitted Python file crosses; inline custom CUDA
source in that file, and use installed dependencies. Do not import reference,
baseline, prebuilt attention/quantization libraries, or unsubmitted sidecars.
Do not modify the judge, timing functions, correctness tests, or submission logger.

The judge runs the pristine upstream check.py, then additional seeded checks.
KDA also requires output cosine >= 0.98 and relative L2 error <= 0.05 to reject
near-zero shortcuts. Mega checks all four layers' updated states, including the
newest cache/conv rows, at every context length; it profiles two warmed steps at
each context and requires exactly one CUDA compute kernel per step. No CUDA
graphs or torch.compile for Mega. Input-dependent work must remain in the call;
only compilation and input-independent preparation may happen before timing.
Final winners need a source/trace audit in addition to these automated checks.

Score = 1000 / geometric-mean latency in microseconds across the shape sweep;
higher is better, with zero reserved for invalid submissions. KDA uses median
of 20 CUDA-event timings; before every timed call the judge refills the same five
input tensors in place with fresh random content and checks that call's output
against the reference, so a remembered output is never correct. Mega uses median
of 5 synchronized wall-clock trials in microseconds/token, with initial
token/state allocation outside timing.
This is forum-kernelbench-v2.1, not the public leaderboard score. Feedback includes
per-shape timings, kernel names/counts, hardware, and errors. Save detailed traces
or diagnostics you need from the returned feedback in your workspace.

Every attempt is snapshotted under /logs/agent/runs and logged in
/logs/agent/submissions.jsonl. The submit helper automatically keeps the highest
valid score's exact code at /app/best/solution.py; that file is regraded at the end.
Never replace it manually with an unverified candidate. Keep iterating within
your budget; there is no fixed target score or artificial performance ceiling.
