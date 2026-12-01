#!/bin/bash
# Oracle smoke: NOT a real solution. Prints the repo layout + sorry count for
# reconnaissance, then submits the UNMODIFIED repo — proves agent-image boot + judge eval
# (lake build against the pristine cache + eval_lean.py baseline diff = score 0) + history
# + final-grade wiring end to end.
# NOTE: the smoke yaml runs the REAL agent, not this script; kept for structural parity.
set -x
WS="${EDGEBENCH_WORKSPACE:-/home/workspace}/se-bmk-intern/carleson"
cd "$WS" || exit 1
ls -la
grep -rc "sorry" --include="*.lean" . 2>/dev/null | awk -F: '{s+=$2} END {print "total sorry mentions:", s}'
bash /app/submit.sh
