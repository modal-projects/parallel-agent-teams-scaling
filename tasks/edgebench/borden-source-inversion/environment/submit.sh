#!/bin/bash
# Submit the task workspace (the judge reads answer.json from it) for evaluation.
exec python3 /app/submit.py "$@"
