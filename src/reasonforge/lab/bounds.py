import time
from fractions import Fraction

import numpy as np
import z3

from ..core import digest
from ..solver import Layers, exact


def bounded(
    w: Layers, x: np.ndarray, S: tuple[int, ...], c: int, ms: int = 30000
) -> dict:
    if (
        not np.isin(x, [0, 1]).all()
        or not set(S) <= set(range(len(x)))
        or c not in (0, 1)
        or len(w[-1][1]) != 2
    ):
        raise ValueError("binary query")
    exact(x[None], w)
    z = [z3.Real(f"x{i}") for i in range(len(x))]
    solver = z3.SolverFor("QF_LRA")
    solver.set(timeout=ms)
    bounds = [(int(a), int(a)) if i in S else (0, 1) for i, a in enumerate(x)]
    for v, (l, h) in zip(z, bounds):
        solver.add(v >= l, v <= h)
    stable = 0
    a = z
    for k, (W, b) in enumerate(w):
        values = []
        intervals = []
        for i, (row, bias) in enumerate(zip(W, b)):
            L = H = int(bias) * 256**k
            for coeff, (low, high) in zip(row.tolist(), bounds):
                L += min(coeff * low, coeff * high)
                H += max(coeff * low, coeff * high)
            affine = z3.Sum([int(q) * v for v, q in zip(a, row)]) + int(bias) * 256**k
            y = z3.Real(f"y{k}_{i}")
            if k + 1 == len(w):
                solver.add(y == affine)
            else:
                if L >= 0 or H <= 0:
                    stable += 1
                    solver.add(y == (affine if L >= 0 else 0))
                else:
                    solver.add(
                        y >= affine,
                        (H - L) * y <= H * (affine - L),
                        z3.Or(y == 0, y == affine),
                    )
                L, H = max(0, L), max(0, H)
            solver.add(y >= L, y <= H)
            values.append(y)
            intervals.append((L, H))
        a, bounds = values, intervals
    solver.add((a[1] > a[0]) != bool(c))
    info = {
        "query": digest(solver.sexpr()),
        "stable": stable,
        "ms": ms,
        "z3": z3.get_version_string(),
    }
    tick = time.perf_counter()
    status = solver.check() if ms > 0 else z3.unknown
    info["elapsed"] = time.perf_counter() - tick
    if status == z3.unsat:
        return {**info, "status": "PROVED"}
    if status == z3.unknown:
        return {
            **info,
            "status": "UNKNOWN",
            "reason": solver.reason_unknown() if ms else "budget",
        }
    witness = [solver.model().eval(v).as_fraction() for v in z]
    if not all(0 <= v <= 1 for v in witness) or any(witness[i] != x[i] for i in S):
        raise RuntimeError("infeasible")
    v0 = witness
    for k, (W, b) in enumerate(w):
        v0 = [
            sum((int(q) * v for q, v in zip(row, v0)), Fraction(int(bi) * 256**k))
            for row, bi in zip(W, b)
        ]
        if k < len(w) - 1:
            v0 = [max(Fraction(0), v) for v in v0]
    if int(v0[1] > v0[0]) == c:
        raise RuntimeError("replay")
    return {**info, "status": "REFUTED", "witness": list(map(str, witness))}
