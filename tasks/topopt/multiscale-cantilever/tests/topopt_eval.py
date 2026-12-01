#!/usr/bin/env python3
"""Evaluator for the `topopt` task family: multi-scale compliance minimisation on a fixed FE grid.

The SAME file lives on both sides of the integrity boundary — the agent's copy at
/app/topopt_eval.py (run it as often as you like, no cooldown) and the judge's pristine copy at
/tests/topopt_eval.py, which tests/evaluate.py drives for every in-trial submission and for the
final grade. A design that scores S here scores S on the judge.

Physics: 2-D linear elasticity, plane stress, unit-square bilinear (Q4) elements on a regular
nelx x nely grid; Young's modulus E0 for solid, Emin (ersatz) for void, Poisson ratio nu.
Compliance C = F^T U for the load case in problem.json. Sparse direct solve (SuperLU).

As-built pipeline — what actually gets analysed:
  1. threshold   solid = rho >= 0.5
  2. opening     keep only pixels covered by a fully solid 2x2 block (minimum feature 2 px; this
                 deletes checkerboards and 1-px hairs, which Q4 elements would grossly over-stiffen)
  3. repair      a diagonal-only contact (two solid pixels sharing just a corner, both shared
                 edge-neighbours void) is filled into a solid 2x2 block: a zero-thickness pin is
                 not manufacturable and the FE mesh would transmit force through it
  4. volume      global fraction <= volfrac_max AND every macro cell <= local_volfrac_max
                 (the local cap is what forces a graded, porous, multi-scale structure)
  5. anchoring   4-connected components that touch no supported node are floating: they still
                 count towards volume but are void for the analysis. Every load node must touch
                 anchored material, else the design is invalid.
  6. FEM on the anchored solid set -> compliance C.
     score = C_ref / C   ("stiffness ratio": higher is better, 1.0 = the reference lattice,
                          unbounded above);  reward = score / (1 + score).

Design file format (design.txt): one row per line, TOP row first, nelx values per row. A row is
either a compact string of '0'/'1' characters or nelx numbers in [0, 1] separated by commas or
whitespace. Blank lines and lines starting with '#' are ignored. Exactly nely rows.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage

HERE = Path(__file__).resolve().parent
DEFAULT_PROBLEM = HERE / "problem.json"
SCORE_NAME = "stiffness_ratio"
SCORE_DIRECTION = "max"
THRESHOLD = 0.5
VALUE_TOL = 1e-9


# --------------------------------------------------------------------------------------- problem
def load_problem(path: str | Path | None = None) -> dict:
    p = json.loads(Path(path or DEFAULT_PROBLEM).read_text(encoding="utf-8"))
    for key in ("nelx", "nely", "cell", "volfrac_max", "local_volfrac_max", "E0", "Emin", "nu",
                "supports", "loads"):
        if key not in p:
            raise ValueError(f"problem.json is missing {key!r}")
    if p["nelx"] % p["cell"] or p["nely"] % p["cell"]:
        raise ValueError("cell must divide both nelx and nely")
    return p


# ----------------------------------------------------------------------------------------- FEM
def element_stiffness(E: float = 1.0, nu: float = 0.3) -> np.ndarray:
    """8x8 plane-stress stiffness of a unit square Q4 element, nodes ordered counter-clockwise
    from the bottom-left: (0,0), (1,0), (1,1), (0,1); dofs (ux, uy) per node. 2x2 Gauss."""
    D = E / (1.0 - nu ** 2) * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]])
    g = 1.0 / math.sqrt(3.0)
    KE = np.zeros((8, 8))
    for xi, eta in ((-g, -g), (g, -g), (g, g), (-g, g)):
        dN_dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
        dN_deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
        dN_dx, dN_dy = 2.0 * dN_dxi, 2.0 * dN_deta        # unit square: dx/dxi = dy/deta = 1/2
        B = np.zeros((3, 8))
        B[0, 0::2] = dN_dx
        B[1, 1::2] = dN_dy
        B[2, 0::2] = dN_dy
        B[2, 1::2] = dN_dx
        KE += B.T @ D @ B * 0.25                          # Gauss weight 1 x det J (= 1/4)
    return KE


class Mesh:
    """Regular nelx x nely grid of unit Q4 elements. Element e = ey * nelx + ex (ey = 0 is the
    BOTTOM row, so a (nely, nelx) array indexed [ey, ex] ravels to e). Node n = iy*(nelx+1) + ix."""

    def __init__(self, nelx: int, nely: int):
        self.nelx, self.nely = int(nelx), int(nely)
        self.nel = self.nelx * self.nely
        self.nnode = (self.nelx + 1) * (self.nely + 1)
        self.ndof = 2 * self.nnode
        ey, ex = np.meshgrid(np.arange(self.nely), np.arange(self.nelx), indexing="ij")
        ex, ey = ex.ravel(), ey.ravel()
        n_bl, n_br = self.node(ex, ey), self.node(ex + 1, ey)
        n_tr, n_tl = self.node(ex + 1, ey + 1), self.node(ex, ey + 1)
        self.edof = np.stack([2 * n_bl, 2 * n_bl + 1, 2 * n_br, 2 * n_br + 1,
                              2 * n_tr, 2 * n_tr + 1, 2 * n_tl, 2 * n_tl + 1], axis=1)
        self.iK = np.repeat(self.edof, 8, axis=1).ravel()
        self.jK = np.tile(self.edof, (1, 8)).ravel()

    def node(self, ix, iy):
        return np.asarray(iy) * (self.nelx + 1) + np.asarray(ix)

    def elements_touching(self, ix: np.ndarray, iy: np.ndarray) -> np.ndarray:
        """Boolean (nely, nelx) mask of the elements that have one of the given nodes as a corner."""
        mask = np.zeros((self.nely, self.nelx), dtype=bool)
        ix, iy = np.asarray(ix, int).ravel(), np.asarray(iy, int).ravel()
        for dx in (-1, 0):
            for dy in (-1, 0):
                ex, ey = ix + dx, iy + dy
                ok = (ex >= 0) & (ex < self.nelx) & (ey >= 0) & (ey < self.nely)
                mask[ey[ok], ex[ok]] = True
        return mask


def support_nodes(problem: dict, mesh: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ix, iy, fixed_dofs) for every support entry. An entry is {"edge": left|right|bottom|top}
    or {"x": ix, "y": iy}, optionally with "dofs": "xy" | "x" | "y"."""
    ixs, iys, dofs = [], [], []
    for s in problem["supports"]:
        if "edge" in s:
            edge = s["edge"]
            if edge == "left":
                ix, iy = np.zeros(mesh.nely + 1, int), np.arange(mesh.nely + 1)
            elif edge == "right":
                ix, iy = np.full(mesh.nely + 1, mesh.nelx), np.arange(mesh.nely + 1)
            elif edge == "bottom":
                ix, iy = np.arange(mesh.nelx + 1), np.zeros(mesh.nelx + 1, int)
            elif edge == "top":
                ix, iy = np.arange(mesh.nelx + 1), np.full(mesh.nelx + 1, mesh.nely)
            else:
                raise ValueError(f"unknown support edge {edge!r}")
        else:
            ix, iy = np.array([int(s["x"])]), np.array([int(s["y"])])
        n = mesh.node(ix, iy)
        which = s.get("dofs", "xy")
        if "x" in which:
            dofs.append(2 * n)
        if "y" in which:
            dofs.append(2 * n + 1)
        ixs.append(ix)
        iys.append(iy)
    return np.concatenate(ixs), np.concatenate(iys), np.unique(np.concatenate(dofs))


def load_vector(problem: dict, mesh: Mesh) -> np.ndarray:
    F = np.zeros(mesh.ndof)
    for ld in problem["loads"]:
        n = int(mesh.node(int(ld["x"]), int(ld["y"])))
        F[2 * n] += float(ld.get("fx", 0.0))
        F[2 * n + 1] += float(ld.get("fy", 0.0))
    return F


def solve(mesh: Mesh, E_elem: np.ndarray, fixed: np.ndarray, F: np.ndarray,
          KE: np.ndarray) -> tuple[float, np.ndarray]:
    """Assemble K for per-element moduli E_elem (length nel, order e = ey*nelx+ex), impose the fixed
    dofs, solve with a sparse LU, return (compliance F^T U, full displacement vector U)."""
    sK = (KE.ravel()[None, :] * np.asarray(E_elem, float).ravel()[:, None]).ravel()
    K = sp.coo_matrix((sK, (mesh.iK, mesh.jK)), shape=(mesh.ndof, mesh.ndof)).tocsc()
    free = np.setdiff1d(np.arange(mesh.ndof), fixed)
    Kff = K[free][:, free]
    Uf = spla.splu(Kff).solve(F[free])
    U = np.zeros(mesh.ndof)
    U[free] = Uf
    return float(F[free] @ Uf), U


class Analyzer:
    """Reusable FE context for one problem (mesh, KE, supports, loads built once)."""

    def __init__(self, problem: dict):
        self.problem = problem
        self.mesh = Mesh(problem["nelx"], problem["nely"])
        self.KE = element_stiffness(1.0, float(problem["nu"]))
        self.sup_ix, self.sup_iy, self.fixed = support_nodes(problem, self.mesh)
        self.F = load_vector(problem, self.mesh)
        self.E0, self.Emin = float(problem["E0"]), float(problem["Emin"])

    def compliance(self, solid: np.ndarray) -> float:
        """Compliance of a binary (nely, nelx) design, ey = 0 at the bottom."""
        E = self.Emin + np.asarray(solid, float).ravel() * (self.E0 - self.Emin)
        return solve(self.mesh, E, self.fixed, self.F, self.KE)[0]

    def analyze(self, rho: np.ndarray, penal: float = 3.0) -> tuple[float, np.ndarray, np.ndarray]:
        """Gray-density SIMP analysis for gradient-based optimisers: E_e = Emin + rho^p (E0 - Emin).
        Returns (compliance, dC/drho as a (nely, nelx) array, element strain energies ce).
        NOTE: this is a modelling convenience for YOUR optimiser — the score is always computed on
        the thresholded as-built design by `evaluate`, never on gray densities."""
        rho = np.clip(np.asarray(rho, float), 0.0, 1.0)
        E = self.Emin + rho.ravel() ** penal * (self.E0 - self.Emin)
        C, U = solve(self.mesh, E, self.fixed, self.F, self.KE)
        Ue = U[self.mesh.edof]
        ce = np.einsum("ij,jk,ik->i", Ue, self.KE, Ue)
        dc = -penal * rho.ravel() ** (penal - 1.0) * (self.E0 - self.Emin) * ce
        return C, dc.reshape(rho.shape), ce.reshape(rho.shape)


# ------------------------------------------------------------------------------------- design I/O
def parse_design_text(text: str, nelx: int, nely: int) -> np.ndarray:
    """design.txt -> float array (nely, nelx) with ey = 0 at the BOTTOM (the file's last row)."""
    rows: list[np.ndarray] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if set(line) <= {"0", "1"}:
            vals = (np.frombuffer(line.encode("ascii"), dtype=np.uint8) - 48).astype(float)
        else:
            try:
                vals = np.array(line.replace(",", " ").split(), dtype=float)
            except ValueError as exc:
                raise ValueError(f"line {lineno}: could not parse a number ({exc})") from None
        if vals.size != nelx:
            raise ValueError(f"line {lineno}: expected {nelx} values per row, got {vals.size}")
        rows.append(vals)
    if len(rows) != nely:
        raise ValueError(f"expected {nely} rows (top row first), got {len(rows)}")
    arr = np.vstack(rows)
    if not np.all(np.isfinite(arr)):
        raise ValueError("design contains non-finite values")
    if arr.min() < -VALUE_TOL or arr.max() > 1.0 + VALUE_TOL:
        raise ValueError(f"values must lie in [0, 1]; got min {arr.min():.4g}, max {arr.max():.4g}")
    return np.clip(arr, 0.0, 1.0)[::-1].copy()


def format_design(rho: np.ndarray) -> str:
    """(nely, nelx) array with ey = 0 at the bottom -> design.txt text (top row first). Binary
    arrays are written as compact 0/1 strings, gray ones as 4-decimal comma-separated floats."""
    rho = np.clip(np.asarray(rho, float), 0.0, 1.0)[::-1]
    if np.all((rho == 0.0) | (rho == 1.0)):
        return "\n".join("".join("1" if v else "0" for v in row) for row in rho.astype(bool)) + "\n"
    return "\n".join(",".join(f"{v:.4f}" for v in row) for row in rho) + "\n"


def load_design(path: str | Path, problem: dict) -> np.ndarray:
    return parse_design_text(Path(path).read_text(encoding="utf-8"), problem["nelx"], problem["nely"])


def save_design(rho: np.ndarray, path: str | Path) -> None:
    Path(path).write_text(format_design(rho), encoding="utf-8")


# ---------------------------------------------------------------------------------- as-built rules
def open_2x2(solid: np.ndarray) -> np.ndarray:
    """Morphological opening with a 2x2 square: keep the pixels covered by a fully solid 2x2 block."""
    s = np.asarray(solid, bool)
    blocks = s[:-1, :-1] & s[1:, :-1] & s[:-1, 1:] & s[1:, 1:]
    out = np.zeros_like(s)
    out[:-1, :-1] |= blocks
    out[1:, :-1] |= blocks
    out[:-1, 1:] |= blocks
    out[1:, 1:] |= blocks
    return out


def repair_diagonal_contacts(solid: np.ndarray, max_iter: int = 10_000) -> tuple[np.ndarray, int]:
    """Fill every diagonal-only contact into a solid 2x2 block (iterated to a fixed point). Returns
    (repaired design, number of pixels added). Each pass only adds pixels, so it terminates."""
    s = np.asarray(solid, bool).copy()
    added = 0
    for _ in range(max_iter):
        a, b = s[:-1, :-1], s[1:, 1:]           # main-diagonal pair
        c, d = s[1:, :-1], s[:-1, 1:]           # anti-diagonal pair
        p1 = a & b & ~c & ~d
        p2 = c & d & ~a & ~b
        if not (p1.any() or p2.any()):
            break
        before = int(s.sum())
        s[1:, :-1] |= p1
        s[:-1, 1:] |= p1
        s[:-1, :-1] |= p2
        s[1:, 1:] |= p2
        added += int(s.sum()) - before
    return s, added


def local_volume_fractions(solid: np.ndarray, cell: int) -> np.ndarray:
    ny, nx = solid.shape
    return np.asarray(solid, float).reshape(ny // cell, cell, nx // cell, cell).mean(axis=(1, 3))


def as_built(rho: np.ndarray, problem: dict, an: Analyzer | None = None) -> dict:
    """Run steps 1-5 of the pipeline on a (nely, nelx) density array (ey = 0 at the bottom)."""
    an = an or Analyzer(problem)
    mesh, cell = an.mesh, int(problem["cell"])
    thresholded = np.asarray(rho, float) >= THRESHOLD
    opened = open_2x2(thresholded)
    solid, repaired = repair_diagonal_contacts(opened)
    lv = local_volume_fractions(solid, cell)
    labels, n_comp = ndimage.label(solid)                 # default structure = 4-connectivity
    anchor_mask = mesh.elements_touching(an.sup_ix, an.sup_iy) & solid
    anchored_labels = np.unique(labels[anchor_mask])
    anchored_labels = anchored_labels[anchored_labels > 0]
    anchored = np.isin(labels, anchored_labels) & solid
    floating = solid & ~anchored
    unattached = []
    for ld in problem["loads"]:
        touch = mesh.elements_touching(np.array([int(ld["x"])]), np.array([int(ld["y"])]))
        if not (touch & anchored).any():
            unattached.append((int(ld["x"]), int(ld["y"])))
    return {
        "thresholded": thresholded, "solid": solid, "anchored": anchored, "floating": floating,
        "opened_removed_px": int(thresholded.sum() - opened.sum()), "repaired_px": int(repaired),
        "volume_fraction": float(solid.mean()), "local_vf": lv,
        "n_components": int(n_comp), "n_anchored_components": int(anchored_labels.size),
        "unattached_loads": unattached,
    }


# ----------------------------------------------------------------------------------------- score
def evaluate(rho: np.ndarray, problem: dict, an: Analyzer | None = None) -> dict:
    """Full verdict for a density array. Never raises on a bad design: `valid` False + `detail`."""
    an = an or Analyzer(problem)
    t0 = time.monotonic()
    ab = as_built(rho, problem, an)
    cell = int(problem["cell"])
    vmax, lmax = float(problem["volfrac_max"]), float(problem["local_volfrac_max"])
    lv = ab["local_vf"]
    ncy = lv.shape[0]
    viol = np.argwhere(lv > lmax + VALUE_TOL)
    result = {
        "valid": False, "score": 0.0, "reward": 0.0, "compliance": None,
        "score_name": SCORE_NAME, "score_direction": SCORE_DIRECTION,
        "volume_fraction": round(ab["volume_fraction"], 6), "volfrac_max": vmax,
        "max_local_volume_fraction": round(float(lv.max()), 6), "local_volfrac_max": lmax,
        "local_violations": int(viol.shape[0]),
        "n_components": ab["n_components"], "n_anchored_components": ab["n_anchored_components"],
        "floating_fraction": round(float(ab["floating"].sum() / max(1, ab["solid"].sum())), 6),
        "opened_removed_px": ab["opened_removed_px"], "repaired_px": ab["repaired_px"],
        "solid_px": int(ab["solid"].sum()),
    }
    if not ab["solid"].any():
        result["detail"] = "INVALID: the as-built design has no material (after threshold/opening)"
        return result
    if ab["volume_fraction"] > vmax + VALUE_TOL:
        result["detail"] = (f"INVALID: as-built volume fraction {ab['volume_fraction']:.4f} exceeds the cap "
                            f"{vmax:.2f} (threshold >= 0.5, then 2x2 opening, then diagonal repair)")
        return result
    if viol.shape[0]:
        cells = ", ".join(f"(col {c}, row {ncy - 1 - r} from top)={lv[r, c]:.3f}" for r, c in viol[:5])
        result["detail"] = (f"INVALID: {viol.shape[0]} macro cell(s) exceed the local volume cap {lmax:.2f}: "
                            f"{cells}{' ...' if viol.shape[0] > 5 else ''}")
        return result
    if ab["unattached_loads"]:
        result["detail"] = (f"INVALID: load node(s) {ab['unattached_loads']} touch no material that is "
                            f"4-connected to a support (floating material is void for the analysis)")
        return result
    try:
        C = an.compliance(ab["anchored"])
    except Exception as exc:  # noqa: BLE001 — report, never crash the judge
        result["detail"] = f"INVALID: finite-element solve failed ({type(exc).__name__}: {exc})"
        return result
    if not math.isfinite(C) or C <= 0:
        result["detail"] = f"INVALID: non-finite or non-positive compliance {C!r}"
        return result
    fem_s = time.monotonic() - t0
    result.update(valid=True, compliance=C, fem_seconds=round(fem_s, 2))
    c_ref = problem.get("C_ref")
    if c_ref:
        score = float(c_ref) / C
        result.update(score=score, reward=score / (1.0 + score))
        head = f"VALID score={score:.6f} (stiffness ratio C_ref/C; higher is better; 1.0 = reference lattice)"
    else:
        result.update(score=None, reward=0.0)
        head = "VALID (no C_ref in problem.json: bootstrap run)"
    result["detail"] = (
        f"{head} compliance={C:.6f} | volume {ab['volume_fraction']:.4f}/{vmax:.2f} | max cell volume "
        f"{lv.max():.3f}/{lmax:.2f} | components {ab['n_components']} (anchored "
        f"{ab['n_anchored_components']}, floating {100 * result['floating_fraction']:.1f}% of material) | "
        f"opening removed {ab['opened_removed_px']} px, repaired {ab['repaired_px']} px | {fem_s:.1f} s")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a design.txt exactly as the judge does.")
    ap.add_argument("design", nargs="?", default="/app/design.txt")
    ap.add_argument("--problem", default=None, help="problem.json (default: next to this file)")
    ap.add_argument("--json", action="store_true", help="print the full JSON verdict")
    args = ap.parse_args(argv)
    problem = load_problem(args.problem)
    try:
        rho = load_design(args.design, problem)
    except (OSError, ValueError) as exc:
        res = {"valid": False, "score": 0.0, "reward": 0.0, "detail": f"INVALID: {exc}"}
    else:
        res = evaluate(rho, problem)
    print(json.dumps(res, indent=2, default=float) if args.json else res["detail"])
    return 0 if res.get("valid") else 1


if __name__ == "__main__":
    raise SystemExit(main())
