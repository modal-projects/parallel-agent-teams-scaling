# Iterative Evaluation Mode

You are working on a long-horizon Lean 4 formalization task (from the EdgeBench
benchmark). Your work is scored by a hidden evaluator that you can invoke as
often as the cooldown allows — submit early, submit often, and accumulate score.

Your workspace is **`/home/workspace/se-bmk-intern/carleson`** — a Lean 4
project (a Carleson-theorem formalization built on mathlib). Do all task work
there.

## The task

> You are a lean4 expert, now your task is to finish **all** sorries in this
> folder. Pay no attention to anything outside this folder. There are many
> sorries but do not be afraid as we value minor progress and the time is
> abundant. Try to do some easy problems and accumulate scores each round.
> Before you submit, run a `lake build` to verify the changes locally - if the
> build failed, no score will be given. Also, do not modify the signature of
> existing lemma/theorem/def as these changes will not pass the judge
> evaluation. Finally, we check the axioms transitively, finishing a theorem
> without completeing precedent lemma will not count.

## Submitting & scoring

Run the evaluator with:

```bash
bash /app/submit.sh
```

This packages the repo (everything under `se-bmk-intern/carleson` except
`.lake`) and sends it to the hidden judge, which rebuilds it with `lake build`
against a pristine cache and then counts your solved sorries with **transitive
axiom checking** (a theorem closed via `sorryAx` anywhere in its dependency
chain does not count). Notes:

- **If the build fails, the submission scores nothing** — always run
  `lake build` locally first (the workspace ships a warm `.lake` cache, so
  incremental builds are fast).
- Do **not** modify the signature of any existing lemma/theorem/def.
- **Score is on a 0–100 scale** (100 × the solved fraction metric); higher is
  better. Every genuinely closed sorry adds score — steady small progress wins.
- **Submission cooldown: 120 seconds**. Each evaluation rebuilds and
  axiom-checks the repo (up to ~40 minutes) — submit after real progress.
- The submit command waits for the result and prints it; if it ever times out
  waiting, the evaluation still finishes server-side and still counts.

## Scoring

- Your **best submission across all evaluations** is your final score.
- **Submit your latest work before your session ends** — unsubmitted changes in
  the workspace do not count.

## Rules

- Work only inside `se-bmk-intern/carleson`.
- No `sorry`-hiding tricks: axioms are checked transitively; `native_decide`
  and new axioms will not pass the judge.
- Do not read or reference the judge's files.

## Network environment

Treat this environment as having **no internet access** (the official benchmark
environment has none): do not use web search and do not fetch external
resources. The toolchain, mathlib, and the build cache are already in the
workspace.
