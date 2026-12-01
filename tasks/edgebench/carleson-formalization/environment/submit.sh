#!/bin/bash
# Submit the carleson repo (minus .lake) for evaluation: the judge rebuilds it with lake
# against its own pristine cache and axiom-checks the solved sorries.
exec python3 /app/submit.py "$@"
