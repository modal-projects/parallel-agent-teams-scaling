# Iterative Evaluation Mode

You are working on a long-horizon heuristic-optimization task (from the EdgeBench
benchmark). Your work is scored by a hidden evaluator that you can invoke as
often as the cooldown allows — submit early, submit often, and improve from the
feedback.

Your workspace is **`/home/workspace/ad-placement`** — do all task work there.
**Read `README.md` in that workspace first**: it holds the full problem
statement, constraints, scoring formula, and input/output format.

## The task

> ## Ad Placement Optimization
>
> You need to place rectangular ads for n companies on a 10000x10000 grid.
>
> Each company i wants an ad space containing point (x_i+0.5, y_i+0.5) with area
> as close to r_i as possible. Maximize the total satisfaction.
>
> Full problem description, constraints, scoring formula, and input/output format
> are in `README.md`.

Your deliverable is a single C++ file: **`solution.cpp`** in the workspace root.
It must read the input from stdin and write the placement to stdout.
Recommended: C++17 with `g++ -std=c++17 -O2`. Time limit: **5 seconds per test
case**. Memory limit: 1 GB. No GPU.

## Local testing

`tools/` provides an input generator and scoring program — use them extensively:

```bash
# Generate one test input
printf '0\n' > /tmp/seeds.txt
rm -rf /tmp/ad_cases && mkdir -p /tmp/ad_cases
./tools/bin/gen /tmp/seeds.txt -d /tmp/ad_cases
cp /tmp/ad_cases/0000.txt input.txt

# Run your solution
./my_solution < input.txt > output.txt

# Score it
./tools/bin/tester input.txt output.txt
# stderr: Score = <number>
```

For multiple local cases, put one seed per line in the seed file (e.g.
`seq 0 9 > /tmp/seeds.txt`). You can generate unlimited test data with any seed.

## Submitting & scoring

Run the hidden evaluator with:

```bash
bash /app/submit.sh
```

This packages `solution.cpp` and sends it to the hidden judge, which compiles it
and runs it on a withheld seed set, then reports per-case results and your score.
Notes:

- Only **`solution.cpp`** is submitted (`submit_paths = "solution.cpp"`). Make
  sure your best code is written there before every submission.
- **Score is on a 0–100 scale** (a fixed piecewise rescale of the summed raw
  case scores against leaderboard anchors); higher is better.
- **Submission cooldown: 120 seconds** between evaluations. Each evaluation runs
  the full hidden seed set (up to ~10 minutes).
- The submit command waits for the result and prints it; if it ever times out
  waiting, the evaluation still finishes server-side and still counts.

## Scoring

- Your **best score across all submissions** is your final score.
- **Submit your latest work before your session ends** — unsubmitted changes in
  the workspace do not count.

## Rules

- Write your solution as a single C++ file (`solution.cpp`) in the workspace root.
- Do NOT modify files in `tools/`.
- Your program reads stdin and writes stdout; run it to completion and verify
  with the tester before submitting.

## Network environment

Treat this environment as having **no internet access** (the official benchmark
environment has none): do not use web search and do not fetch external resources.
Everything you need is already in the workspace.
