"""Independent exact arithmetic test for contradiction among required output inequalities."""

import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import z3
from fiber_certificate import load_case
from scipy.optimize import linprog

from reasonforge.memory import atomic
from reasonforge.solver import exact
from reasonforge.training import quantize


def validate(A: list, b: list, y: list[Fraction], cap: int = 4096) -> bool:
    if len(A) != len(b) or len(y) != len(A) or not A or min(y) < 0:
        return False
    residual = max(
        abs(sum(a * v for a, v in zip(col, y))) for col in zip(*A, strict=True)
    )
    return sum(v * d for v, d in zip(y, b)) + cap * residual < 0


def dual(seed: int, ids: list[int]) -> dict:
    c = load_case(seed)
    w = quantize(c.parent)
    z = exact(c.d.X, w)
    h = exact(c.d.X, w[:-1]).clip(min=0)
    rows = c.g[c.d.source[ids]].flatten()
    labels = np.repeat(c.d.y[ids], 16)
    A = np.column_stack([h[rows], np.full(len(rows), 65536)]) * (
        1 - 2 * labels[:, None]
    )
    b = (z[rows, 0] - z[rows, 1]) * (1 - 2 * labels) - labels
    # First propose nonnegative multipliers numerically. Search exactly on that support.
    M = np.column_stack([np.vstack([A.T, -A.T]), -np.ones(18)])
    lp = linprog(
        np.r_[b, 4096],
        A_ub=M,
        b_ub=np.zeros(18),
        A_eq=[np.r_[np.ones(len(A)), 0]],
        b_eq=[1],
        method="highs",
    )
    support = np.flatnonzero(lp.x[:-1] > 1e-11) if lp.success else np.arange(len(A))
    for idx in (support, np.arange(len(A))):
        s = z3.SolverFor("QF_LRA")
        s.set(timeout=20000)
        y = [z3.Real(f"m{i}") for i in idx]
        t = z3.Real("t")
        s.add(t >= 0, *[v >= 0 for v in y])
        for col in A[idx].T:
            r = z3.Sum([int(a) * v for a, v in zip(col, y)])
            s.add(r <= t, r >= -t)
        s.add(z3.Sum([int(a) * v for a, v in zip(b[idx], y)]) + 4096 * t <= -1)
        if s.check() != z3.sat:
            continue
        weights = [s.model().eval(v).as_fraction() for v in y]
        nz = [i for i, q in enumerate(weights) if q > 0]
        keep = idx[nz]
        wts = [weights[j] for j in nz]
        if not validate(A[keep].tolist(), b[keep].tolist(), wts):
            raise RuntimeError("dual mismatch")
        return {
            "status": "INFEASIBLE_WITHIN_CAP",
            "rows": rows[keep].tolist(),
            "labels": labels[keep].tolist(),
            "multipliers": list(map(str, wts)),
            "A": A[keep].tolist(),
            "b": b[keep].tolist(),
        }
    return {"status": "UNKNOWN"}


if __name__ == "__main__":
    records = []
    for r in json.loads(Path("results/next/balanced.json").read_text()):
        start = time.perf_counter()
        a = dual(r["seed"], r["balanced"]["required"])
        records.append({"seed": r["seed"], "seconds": time.perf_counter() - start, **a})
        print(r["seed"], a["status"], flush=True)
    atomic(Path("results/next/dual.json"), records)
