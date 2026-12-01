#!/bin/bash
# Oracle smoke: NOT a real solution. Prints the task spec (README / problem.md / the shipped
# solution.py template) for reconnaissance, then submits whatever solution/solution.py ships
# in the work image. Proves agent-image boot + judge eval (judge_eval.py imports solution.py)
# + history + final-grade wiring end to end. Score may be low, or the template may be a
# non-runnable stub (valid=false) — either still exercises the round-trip.
# NOTE: the smoke yaml runs the REAL agent, not this script; kept for structural parity with
# the other edgebench ports + for local docker-compose testing.
set -x
WS="${EDGEBENCH_WORKSPACE:-/home/workspace/045_graph_node_classification}"
cd "$WS" || exit 1
echo "===== README.md ====="; sed -n '1,120p' README.md 2>/dev/null
echo "===== solution/problem.md ====="; sed -n '1,200p' solution/problem.md 2>/dev/null
echo "===== solution/solution.py (shipped) ====="; sed -n '1,200p' solution/solution.py 2>/dev/null
ls -la solution/ 2>/dev/null
[ -f solution/solution.py ] || echo "WARN: no solution/solution.py shipped in the work image"
bash /app/submit.sh
