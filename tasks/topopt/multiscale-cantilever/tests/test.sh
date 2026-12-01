#!/bin/bash
set -uo pipefail
mkdir -p /logs/verifier
python3 /tests/evaluate.py 2>&1 | tee /logs/verifier/evaluation.log
