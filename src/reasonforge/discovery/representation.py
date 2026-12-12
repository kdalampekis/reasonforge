from fractions import Fraction
from itertools import combinations

import numpy as np
import z3
from scipy.optimize import linprog

from ..regions.feasibility import intersection


def collision(h: np.ndarray, y: np.ndarray) -> tuple[int, int] | None:
    seen: dict[bytes, int] = {}
    for j, row in enumerate(h):
        i = seen.setdefault(row.tobytes(), j)
        if y[i] != y[j]:
            return i, j
    return None


def separator(h: np.ndarray, y: np.ndarray) -> dict:
    if (
        h.dtype.kind not in "iu"
        or h.ndim != 2
        or y.shape != (len(h),)
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("integer binary features")
    pair = collision(h, y)
    if pair:
        return {"status": "INFEASIBLE", "collision": pair}
    a = np.column_stack([h, np.ones(len(h), dtype=int)])
    scale = np.maximum(abs(a).max(0), 1)
    lp = linprog(
        np.zeros(a.shape[1]),
        A_ub=a / scale * (1 - 2 * y.astype(int)[:, None]),
        b_ub=-np.ones(len(a)),
        bounds=(None, None),
    )
    if lp.success:
        for k in (20, 32, 48):
            w = [round(x * 2**k) for x in lp.x / scale]
            margins = (a.astype(object) @ w) * (2 * y.astype(int) - 1)
            if margins.min() > 0:
                return {
                    "status": "FEASIBLE",
                    "weights": w,
                    "minimum": int(margins.min()),
                }
    proof = intersection(h, dict(enumerate(map(int, y))))
    return {"status": "INFEASIBLE", "hull": proof} if proof else {"status": "UNKNOWN"}


def margin(h: np.ndarray, y: np.ndarray, scale: int, den: int, ms: int = 1500) -> dict:
    if (
        scale <= 0
        or den <= 0
        or h.dtype.kind not in "iu"
        or not np.isin(y, [0, 1]).all()
        or len(y) != len(h)
    ):
        raise ValueError("margin")
    a = np.column_stack([h, np.full(len(h), scale)]) * (2 * y.astype(int)[:, None] - 1)
    s = z3.SolverFor("QF_LRA")
    s.set(timeout=ms)
    w = [z3.Real(f"w{i}") for i in range(a.shape[1])]
    u = [z3.Real(f"u{i}") for i in range(a.shape[1])]
    for v, b in zip(w, u):
        s.add(v <= b, -v <= b)
    s.add(z3.Sum(u) <= 1)
    for i, row in enumerate(a):
        s.assert_and_track(
            den * z3.Sum([int(k) * v for k, v in zip(row, w)]) >= scale, f"r{i}"
        )
    r = s.check()
    if r == z3.unknown:
        return {"status": "UNKNOWN", "detail": s.reason_unknown()}
    if r == z3.unsat:
        return {
            "status": "INFEASIBLE",
            "core": [int(str(t)[1:]) for t in s.unsat_core()],
        }
    weights = [s.model().eval(v, model_completion=True).as_fraction() for v in w]
    assert sum(map(abs, weights)) <= 1 and min(
        sum(int(k) * v for k, v in zip(row, weights)) for row in a
    ) >= Fraction(scale, den)
    return {"status": "FEASIBLE", "weights": list(map(str, weights))}


def expansions(h: np.ndarray, y: np.ndarray, library: np.ndarray) -> list[dict]:
    return [
        dict(columns=list(cols), **separator(np.column_stack((h, library[:, cols])), y))
        for size in range(library.shape[1] + 1)
        for cols in combinations(range(library.shape[1]), size)
    ]
