#!/usr/bin/env python3
"""Write the reference design — a lattice of 3-px bars along every macro-cell boundary.

It satisfies every constraint (volume 0.2854 <= 0.30, every cell <= 0.36 <= 0.60, one anchored
component, load attached, nothing removed by the 2x2 opening) and defines score 1.0. It is a starting point, not a hint: any density
field that passes the as-built rules is a legal submission.

    python3 /app/starter.py [/app/design.txt]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import topopt_eval as te  # noqa: E402


def lattice(problem: dict, width: int = 3) -> np.ndarray:
    """Bars of `width` px centred on every interior cell boundary, plus 2-px pads along the four
    domain edges (a 1-px edge bar would not survive the judge's 2x2 opening)."""
    nelx, nely, cell = problem["nelx"], problem["nely"], problem["cell"]

    def bars(n: int) -> np.ndarray:
        m = np.zeros(n, dtype=bool)
        for b in range(cell, n, cell):
            lo = b - width // 2
            m[lo:lo + width] = True
        pad = max(2, width - 1)
        m[:pad] = True
        m[n - pad:] = True
        return m

    col, row = bars(nelx), bars(nely)
    return (row[:, None] | col[None, :]).astype(float)     # (nely, nelx), ey = 0 at the bottom


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/app/design.txt"
    problem = te.load_problem()
    te.save_design(lattice(problem), out)
    print(f"wrote the reference lattice to {out}")
