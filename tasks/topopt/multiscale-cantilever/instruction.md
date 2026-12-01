# Multi-scale topology optimization: the porous cantilever

You are working on a long-horizon structural-design task derived from *Multi-scale topology
optimization using neural networks* (Chen, Liu, Wang & Kara, Engineering with Computers 41, 2025;
arXiv 2404.08708). The paper designs graded multi-scale structures — a macro layout whose every
cell is a microstructure — and its central difficulty is keeping neighbouring cells connected while
each cell is pushed toward its performance limit. Here that problem is posed as a benchmark with a
deterministic finite-element judge you can query as often as you like: **submit early, submit
often, and improve from the feedback.**

## The problem

Design domain: a **320 × 160** grid of unit square elements (2:1 cantilever), analysed with 2-D
plane-stress linear elasticity (bilinear Q4 elements, E = 1 for solid, 1e-9 for void, ν = 0.3).

- **Support:** the whole left edge (x = 0) is clamped in x and y.
- **Load:** a unit downward force spread over the three nodes at x = 320, y ∈ {79, 80, 81}
  (right-edge mid-height; y counts up from the bottom edge, x from the left edge).
- **Macro cells:** the domain is a 16 × 8 grid of **20 × 20-element cells**.
- **Objective:** minimise the compliance C = Fᵀu of the as-built design.
- **Constraints:** as-built volume fraction ≤ **0.30** of the domain, AND the volume fraction of
  **every macro cell ≤ 0.60**. The local cap is what makes this multi-scale: no cell may be solid,
  so the structure must be a graded, porous, cell-by-cell microstructure whose cells connect.

Everything about the problem is in `/app/problem.json`.

## Your deliverable

A density field over the 320 × 160 grid, written as a text file (default `/app/design.txt`):

- one row per line, **top row first**, 320 values per row, 160 rows;
- a row is either a compact string of `0`/`1` characters or 320 numbers in [0, 1] separated by
  commas or whitespace; blank lines and lines starting with `#` are ignored.

`/app/topopt_eval.py` has `save_design(array, path)` / `load_design(path, problem)` for the format
(arrays are indexed `[ey, ex]` with `ey = 0` the *bottom* row; the writer flips them for you).

## What the judge scores: the as-built design

The judge never scores gray densities. It turns your file into a manufacturable binary design and
analyses that:

1. **threshold** — solid where value ≥ 0.5;
2. **opening** — only pixels covered by a fully solid 2 × 2 block survive (minimum feature 2 px;
   checkerboards and 1-px hairs vanish — Q4 elements would grossly over-stiffen them);
3. **repair** — two solid pixels touching only at a corner (both shared edge-neighbours void) are
   filled into a solid 2 × 2 block (no zero-thickness pin joints);
4. **volume** — global fraction ≤ 0.30 and every 20 × 20 cell ≤ 0.60 on the repaired design, else
   the submission is **invalid** (score 0);
5. **anchoring** — 4-connected components that touch no clamped node are *floating*: they still
   count toward the volume but are void for the analysis. If a load node touches no anchored
   material the submission is invalid;
6. **FEM** on the anchored design → compliance C.

**Score = C_ref / C** (“stiffness ratio”, higher is better, no cap), where C_ref is the compliance
of the reference lattice shipped as `/app/design.txt` (3-px bars centred on every cell boundary,
2-px pads along the domain edges, volume 0.285). So the starting design scores exactly **1.0** and
a design twice as stiff scores 2.0.

## Tools in `/app`

| File | Purpose |
|---|---|
| `problem.json` | mesh, cells, caps, supports, loads, `C_ref` |
| `design.txt` | the reference lattice (score 1.0) — overwrite it or write new files |
| `evaluate.py` | `python3 /app/evaluate.py [design.txt] [--json]` — the judge's exact verdict, locally, no cooldown |
| `topopt_eval.py` | the evaluator as a library: `Analyzer(problem).compliance(binary)`, `Analyzer.analyze(rho, penal)` (SIMP-style compliance + dC/dρ for gradient methods), `as_built`, `evaluate`, `save_design` |
| `starter.py` | regenerates the reference lattice |
| `submit.sh` | `bash /app/submit.sh [design.txt]` — sends a design to the judge |

Python 3 with numpy, scipy, matplotlib, pillow and CPU torch is installed. You have 4 CPUs and no
GPU; one 320 × 160 FEM solve takes about a second. `Analyzer.analyze` gives you gray-density
compliance and sensitivities so you can run SIMP/OC/MMA, level-set, or the paper's neural density
parameterisation (local + global coordinates → density) without writing an FE solver — but the
score is always the as-built binary design, so close the gray-to-binary gap deliberately
(projection, continuation, post-processing that respects the 2 × 2 opening and the caps).

## Submitting & scoring

```bash
bash /app/submit.sh /app/design.txt
```

The judge runs the same evaluator on its own copy of the code and prints the verdict (score,
compliance, volume, cell maximum, components, pixels removed/repaired). Every submission is
logged to `/logs/agent/submissions.jsonl` and snapshotted under `/logs/agent/runs/`. **The best
valid submission is kept automatically at `/app/best/design.txt`, and that file is re-graded at the
end of your session: it is your final score.** Invalid and worse submissions never overwrite it.
There is no cooldown, but submissions are graded one at a time.

## Rules

- Your work product is the design; the judge's constraints are the only ones that matter. Any
  method is fair — SIMP, level-set, evolutionary, the paper's neural network, hand construction.
- Do not modify `/app/submit.py`, `/app/submit.sh` or `/app/best/` by hand (a manual copy into
  `/app/best/` of an unverified design can only lower your final score).
- Editing `/app/topopt_eval.py` changes nothing the judge does — it uses its own copy.
- Keep iterating for the whole budget; there is no target score.

## Network environment

Treat this environment as having **no internet access**: do not use web search and do not fetch
external resources. Everything you need is in `/app`.
