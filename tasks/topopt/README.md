# topopt — multi-scale topology optimization tasks

Source paper: Chen, Liu, Wang & Kara, **"Multi-scale topology optimization using neural networks"**,
Engineering with Computers 41, 3313–3327 (2025), doi:10.1007/s00366-025-02156-6 (CC-BY;
arXiv 2404.08708; code github.com/HongRayChen/MSNN). The paper represents a graded multi-scale
structure with one neural network over (global cell coordinate, local coordinate) → density and
argues the hard part of multi-scale design is keeping neighbouring microstructure cells
*connected* while each is pushed toward its performance limit.

This source turns that setting into a harness task with a continuous, deterministic score and a
sealed judge the agent can query without limit — the same shape as the EdgeBench / MLS-Bench /
KernelBench tasks in this repo.

| Task | Domain | Constraints | Metric |
|---|---|---|---|
| `topopt/multiscale-cantilever` | 320×160 Q4 grid (2:1 cantilever), clamped left edge, unit load over 3 nodes at the right-edge mid-height; 16×8 macro cells of 20×20 | as-built volume ≤ 0.30 **and every cell ≤ 0.60** (the multi-scale/porosity constraint) | **stiffness ratio** = C_ref / C of the as-built design (max, uncapped; 1.0 = reference lattice) |

## Protocol (`topopt-multiscale-v1`)

The agent's deliverable is a **density field** (`design.txt`: 160 rows top-first × 320 values in
[0,1], compact `0/1` strings allowed). The judge — `tests/evaluate.py` driving the pristine
`tests/topopt_eval.py` — never scores gray densities. It builds the *as-built* design and analyses
that:

1. threshold at 0.5;
2. **2×2 opening** — only pixels covered by a fully solid 2×2 block survive (min feature 2 px). This
   is what makes the FE score un-gameable: checkerboards and 1-px hairs, which Q4 elements
   over-stiffen enormously, vanish instead of being rewarded;
3. **diagonal repair** — two solid pixels sharing only a corner (both shared edge-neighbours void)
   are filled into a solid 2×2 block, so the mesh never transmits force through a zero-thickness pin;
4. **volume gates** — global ≤ 0.30 and every 20×20 cell ≤ 0.60, else invalid (score 0);
5. **anchoring** — 4-connected components touching no clamped node are floating: they count toward
   volume but are void in the analysis; a load node touching no anchored material is invalid;
6. plane-stress FEM (E0 = 1, Emin = 1e-9, ν = 0.3, sparse LU) → compliance C.

Score = C_ref / C with C_ref = 1163.2287 (the shipped lattice: 3-px bars centred on every interior
cell boundary + 2-px edge pads, volume 0.2854, cells 0.2775–0.36). Reward = score / (1 + score).
Invalid → score 0, reward 0, and a `detail` string saying which rule failed.

The agent has the identical evaluator at `/app/evaluate.py` / `/app/topopt_eval.py` (plus
`Analyzer.analyze(rho, penal)` = SIMP compliance + sensitivities so it need not write an FE solver)
and CPU torch for neural density parameterisations. One 320×160 solve is ~1 s on 4 CPUs.

## Wiring

- **Verifier:** shared mode (`agentteams.sources`, port 8082): the agent image serves the in-trial
  judge by running `tests/test.sh`, the same grader the final grade runs. The judge and agent copies
  of `topopt_eval.py` / `problem.json` are asserted byte-identical by `tests/test_topopt_source.py`.
- **Artifact:** `/app/best/design.txt`. `submit.py` snapshots every submission under `/logs/agent/runs/`,
  writes `valid` rows to `submissions.jsonl`, and promotes only a strictly better valid score.
- **Resources:** agent 4 cpu / 16 GB, verifier 4 cpu / 8 GB (task.toml `[verifier.resources]`), no GPU.
- **Oracle:** `solution/solve.sh` regenerates the lattice and promotes it → reward 0.5, score 1.0.

## Calibration (local, same evaluator)

| Design | As-built volume | Score | Note |
|---|---|---|---|
| Reference lattice (`starter.py`) | 0.2854 | 1.000 | by definition |
| Lattice with 3-px instead of 2-px edge flanges | 0.296 | > 1 | the monotonicity check in `tests/test_topopt_source.py` |
| Plain SIMP (OC, cone filter r=2.5, 150 it, global cap only), thresholded at 0.5 | 0.3003 | invalid | gray volume 0.30 thresholds to 0.30+ε; every support cell is ~solid (cell max 0.99) |
| … same field, quantile-binarised to volume 0.30 and over-cap cells *shaved* (weakest pixels dropped to 0.60) | 0.257 | 0.971 | shaving the support cells destroys them — worse than the lattice |
| … same field, quantile-binarised and over-cap cells made *porous* (regular void squares punched, walls kept) | 0.234 | **3.84** | a one-off post-process; 0.07 of volume budget unused, so more is available |
| SIMP with a per-cell multiplicative rescale toward 0.57 (gray), quantile-binarised | 0.267 | invalid | the capped support cells flatten to uniform gray and vanish at the threshold: nothing anchored |
| Full solid domain | 1.0 | invalid (29.2 by compliance alone) | the physical ceiling of the stiffness ratio is far above any legal design |

Reading: the plain-SIMP gray optimum (compliance ≈105, ratio ≈11) is unreachable under the per-cell cap; a
straightforward "optimise, binarise, make dense cells porous" pipeline gets ≈3.8 and leaves budget on the
table; the gap between 3.8 and ~11 is where the multi-scale research lives (graded microstructure that
carries the support moment at 60 % density, connectivity across cells, using the whole 0.30 budget).

## Running

```bash
uv run --extra dev pytest -q tests/test_topopt_source.py                  # contract tests, ~15 s
agentteams task check topopt/multiscale-cantilever --backend docker      # the lattice through the harness
agentteams run experiments/smoke.yaml                                    # one Sonnet agent, at most 20 min
```

The reference solution through the full contract on Modal takes ~110 s including the image build and scores 1.00.

## Known limits

- Q4 elements on a fixed grid: the score is the FE compliance of the as-built design, not a
  converged continuum value; compare designs *within* the task.
- The 2×2 opening imposes a minimum feature of 2 px but no minimum *void* size; 1-px slits are
  legal and physical (a real separation).
- A second load case or a second geometry is a new `problem.json` + task dir; the evaluator is
  problem-agnostic.
