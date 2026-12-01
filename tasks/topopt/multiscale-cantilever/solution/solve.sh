#!/bin/bash
# Oracle (agentless smoke): the reference lattice through the full contract -> score 1.0.
set -eu
python3 /app/starter.py /app/design.txt
python3 /app/evaluate.py /app/design.txt
mkdir -p /app/best
cp /app/design.txt /app/best/design.txt
