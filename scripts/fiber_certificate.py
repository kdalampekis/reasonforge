"""Find small infeasible sets by approximate search and certify them with exact rational arithmetic."""

import json
import time
from pathlib import Path

import numpy as np
import z3
from geometry_study import load_case
from scipy.optimize import linprog

from reasonforge.core import digest
from reasonforge.memory import atomic
from reasonforge.solver import exact
from reasonforge.training import quantize


def certificate(seed: int, anchors: list[int]) -> dict:
    c = load_case(seed)
    w = quantize(c.parent)
    scores = exact(c.d.X, w)
    h = np.maximum(exact(c.d.X, w[:-1]), 0)
    rows = c.g[c.d.source[anchors]].ravel()
    labels = np.repeat(c.d.y[anchors], 16)
    # A delta <= b. All values are integer numerators.
    sign = 1 - 2 * labels
    A = sign[:, None] * np.column_stack([h[rows], np.full(len(rows), 65536)])
    b = sign * (scores[rows, 0] - scores[rows, 1]) - labels
    # Scouting only. Multipliers for a small subset must be checked exactly.
    scale = np.maximum(1, np.abs(A).max(1))
    lp = linprog(
        b / scale,
        A_eq=np.vstack([(A / scale[:, None]).T, np.ones(len(A))]),
        b_eq=[0.0] * 9 + [1.0],
        bounds=(0, None),
        method="highs",
    )
    support = np.flatnonzero(lp.x > 1e-10) if lp.success else np.arange(len(A))
    for idx in (support, np.arange(len(A))):
        x = [z3.Real(f"x{i}") for i in range(9)]
        s = z3.SolverFor("QF_LRA")
        s.set(timeout=15000)
        s.add(z3.Sum([z3.Abs(v) for v in x]) <= 4096)
        for i in idx:
            s.add(z3.Sum([int(v) * u for v, u in zip(A[i], x)]) <= int(b[i]))
        r = s.check()
        if r == z3.unsat:
            return {
                "status": "INFEASIBLE_WITHIN_CAP",
                "query": digest(s.sexpr()),
                "rows": rows[idx].tolist(),
                "labels": labels[idx].tolist(),
                "A": A[idx].tolist(),
                "b": b[idx].tolist(),
            }
    return {"status": "UNKNOWN", "relaxation": str(r)}


if __name__ == "__main__":
    results = []
    for r in json.loads(Path("results/next/balanced.json").read_text()):
        tic = time.perf_counter()
        evidence = certificate(r["seed"], r["balanced"]["required"])
        print(r["seed"], evidence["status"], len(evidence.get("rows", [])), flush=True)
        results.append(
            {"seed": r["seed"], "seconds": time.perf_counter() - tic, **evidence}
        )
    atomic(Path("results/next/fibers.json"), results)
