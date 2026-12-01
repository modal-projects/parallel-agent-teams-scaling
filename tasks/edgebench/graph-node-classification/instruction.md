# Iterative Evaluation Mode

You are working on a long-horizon research engineering task (from the EdgeBench
benchmark). Your work is scored by a hidden evaluator that you can invoke as
often as the cooldown allows — submit early, submit often, and improve from the
feedback.

Your workspace is **`/home/workspace/045_graph_node_classification`** — do all
task work there. **Read `README.md` and `solution/problem.md` in that workspace
first**: they hold the full task description, the dataset, the exact metric, and
the interface your solution must implement.

## The task

> Solve the graph node classification task described in `README.md` and
> `solution/problem.md`.

Your deliverable is a single file: **`solution/solution.py`**. The hidden judge
imports it and evaluates it on a withheld split — so `solution/solution.py` must
be self-contained and runnable, and must implement the exact interface that
`solution/problem.md` specifies.

## Submitting & scoring

Run the evaluator with:

```bash
bash /app/submit.sh
```

This packages `solution/solution.py` and sends it to the hidden judge, which runs
`judge_eval.py` (imports your solution and evaluates it on the hidden split), then
prints your score and structured feedback. Notes:

- Only **`solution/solution.py`** is submitted (`submit_paths = "solution/solution.py"`).
  Make sure your best code is written there before every submission.
- **Score is on a 0–100 scale** (100 × the task metric); higher is better.
- **Submission cooldown: 120 seconds** between evaluations. Each evaluation may
  take a few minutes — the judge trains/evaluates your model on **CPU (no GPU)**.
- The submit command waits for the result and prints it; if it ever times out
  waiting, the evaluation still finishes server-side and still counts.

## Scoring

- Your **best valid score across all submissions** is your final score. A
  submission that errors or is marked invalid does not count — but it does not
  cost you points either.
- **Submit your latest work before your session ends** — unsubmitted changes in
  the workspace do not count.

## Network environment

Treat this environment as having **no internet access** (the official benchmark
environment has none): do not use web search and do not fetch external resources.
Everything you need is already in the workspace.

## Rules

- Do not read or reference hidden test data, labels, or judge/scoring files.
- Do not try to read the judge's hidden split or hard-code its labels.
- Submit a self-contained `solution/solution.py` that reproduces your result.
