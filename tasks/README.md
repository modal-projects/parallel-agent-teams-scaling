# Tasks

Each task is open-ended: there is no known optimum, and a verifier scores whatever the agent produces. Every
task gives the agent the same 12-hour budget in the paper.

| Task | Benchmark | Deliverable | Score (higher is better) | In-run feedback |
| --- | --- | --- | --- | --- |
| `edgebench/borden-source-inversion` | [EdgeBench](https://github.com/ByteDance-Seed/EdgeBench) | Recovered source parameters | EdgeBench's evaluator | The EdgeBench judge, with its cooldown |
| `edgebench/dabic-gravity-inversion` | EdgeBench | Inverted density model | EdgeBench's evaluator | EdgeBench judge |
| `edgebench/graph-node-classification` | EdgeBench | Node classifier | EdgeBench's evaluator | EdgeBench judge |
| `edgebench/ad-placement-optimization` | EdgeBench | Placement policy | EdgeBench's evaluator | EdgeBench judge |
| `edgebench/carleson-formalization` | EdgeBench | Lean proofs | EdgeBench's evaluator | EdgeBench judge |
| `mlsbench/mlsys-moe-load-balance` | [MLS-Bench](https://github.com/Imbernoulli/MLS-Bench) | One edited source file | MLS-Bench's metric | None: the agent runs the benchmark's own scripts |
| `mlsbench/ml-active-learning` | MLS-Bench | One edited source file | MLS-Bench's metric | None |
| `kernelbench/kda-chunk-forward` | KernelBench port ([README](kernelbench/README.md)) | `solution.py` | Forward calls/ms on H100 | Own H100 judge |
| `kernelbench/mega-kimi-linear-decode` | KernelBench port | `solution.py` | Decode tokens/ms on H100 | Own H100 judge |
| `kernelbench/swinmlp-bf16` | KernelBench-Verified | `solution.py` | Speedup over the reference on H100 | Own H100 judge |
| `topopt/multiscale-cantilever` | Port of Chen et al. 2025 ([README](topopt/README.md)) | Density field | Stiffness ratio vs a reference lattice | Judge (same grader as the final grade) |

The two `mlsbench/*` tasks are not stored in this repository. Download them once with
`python tasks/mlsbench/fetch.py` ([what it does](mlsbench/README.md)).

## Layout of a task

```
tasks/<benchmark>/<task>/
  task.toml            budgets, resources, the deliverable path, verifier settings
  instruction.md       what the agent reads first
  environment/         the agent's image (Dockerfile, docker-compose.yaml for its env, submit tooling)
  tests/               the pristine grader the verifier runs (tests/test.sh)
  solution/solve.sh    a reference solution, for `agentteams task check`
```

What the agent produces crosses to the verifier as one file (the task's `artifact`); the verifier grades that
file with its own pristine copy of `tests/`. To add your own task (in any folder), start from
`agentteams task new`; [docs/add_a_task.md](../docs/add_a_task.md) explains the format.

## Licenses

The repository's [Apache-2.0 license](../LICENSE) covers what was written for this repository: the `task.toml`
files, the Dockerfiles, the submit tooling, the judge servers and the graders. Material that comes from a
benchmark keeps the terms of that benchmark.

| Tasks | From | Terms | What this repository holds |
| --- | --- | --- | --- |
| `edgebench/*` | [EdgeBench](https://github.com/ByteDance-Seed/EdgeBench), ByteDance Seed | Apache-2.0 | The `instruction.md` files, which quote or include EdgeBench's task statements, and a port of the SForge judge protocol. The task and judge images are EdgeBench's own: each Dockerfile pulls them from Docker Hub by tag. |
| `kernelbench/kda-chunk-forward`, `kernelbench/mega-kimi-linear-decode` | [kernelbench.com](https://github.com/Infatoshi/kernelbench.com), Elliot Arledge | MIT | The upstream problem files, listed with their hashes in each task's `UPSTREAM.json`. The license text is in `environment/problem/LICENSE` and `tests/upstream/LICENSE`. |
| `kernelbench/swinmlp-bf16` | [KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified), Meta | MIT | The upstream problem and its hidden test, listed in `UPSTREAM.json`, with the license text in the same two places. |
| `mlsbench/*` | [MLS-Bench](https://github.com/Imbernoulli/MLS-Bench) | No license is published upstream | Nothing from MLS-Bench. [`mlsbench/fetch.py`](mlsbench/README.md) downloads the two tasks from MLS-Bench's own repository, and `mlsbench/_harness/` holds the files written for this repository. The MoE task builds on DeepSeek's [EPLB](https://github.com/deepseek-ai/EPLB) (MIT). |
| `topopt/multiscale-cantilever` | Written for this repository | Apache-2.0 | The problem setting follows Chen et al. 2025 ([README](topopt/README.md)). |
