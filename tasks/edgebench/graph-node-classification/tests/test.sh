#!/bin/bash
# No reward-0 fallback here on purpose: if evaluate.py exits without writing
# reward.txt (judge dead, no history), the missing file makes the harness record
# status=error instead of a silent 0 that masks real agent work.
mkdir -p /logs/verifier
python3 /tests/evaluate.py 2>&1 | tee /logs/verifier/evaluation.log
