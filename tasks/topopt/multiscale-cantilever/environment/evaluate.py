#!/usr/bin/env python3
"""Local evaluator — the exact verdict the judge would give, no cooldown, run it as often as you like.

    python3 /app/evaluate.py [/app/design.txt] [--json]

Exit code 0 = valid design, 1 = invalid (the message says why). Importable pieces live in
/app/topopt_eval.py (Analyzer.analyze for SIMP-style gradients, as_built, evaluate, save_design).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import topopt_eval  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(topopt_eval.main(sys.argv[1:]))
