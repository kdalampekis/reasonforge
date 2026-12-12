"""Independent sufficient bounds for timed margin checks and global augmentation proofs."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case
from scipy.optimize import linprog

from reasonforge.memory import atomic
from reasonforge.regions.feasibility import propagate, replay
from reasonforge.solver import exact
from reasonforge.training import quantize


def bound(h, y, scale, den):
    signed = np.column_stack([h, np.full(len(h), scale)]) * (2 * y[:, None] - 1)
    a = signed / scale
    lp = linprog(
        np.ones(a.shape[1] * 2), A_ub=np.column_stack((-a, a)), b_ub=-np.ones(len(a))
    )
    if lp.success:
        w = np.round((lp.x[: a.shape[1]] - lp.x[a.shape[1] :]) * 2**32).astype(object)
        v = [int(x) for x in w]
        norm = sum(map(abs, v))
        if norm and min(signed.astype(object) @ v) * den >= scale * norm:
            return {"status": "FEASIBLE", "weights": v, "norm": norm}
    # Any convex combination of the signed rows bounds the minimum signed margin.
    res = linprog(
        np.r_[np.zeros(len(a)), 1],
        A_ub=np.column_stack((np.vstack((a.T, -a.T)), -np.ones(2 * a.shape[1]))),
        b_ub=np.zeros(2 * a.shape[1]),
        A_eq=[np.r_[np.ones(len(a)), 0]],
        b_eq=[1],
    )
    if res.success:
        weights = [round(x * 2**32) for x in res.x[:-1]]
        norm = sum(weights)
        if min(weights) >= 0 and norm:
            upper = Fraction(max(abs(signed.astype(object).T @ weights)), scale * norm)
            if upper < Fraction(1, den):
                return {
                    "status": "INFEASIBLE",
                    "dual": {str(i): v for i, v in enumerate(weights) if v},
                    "upper": str(upper),
                }
    return {"status": "UNKNOWN"}


def main() -> None:
    torch.set_num_threads(1)
    results = []
    for seed in (11, 23, 37, 53, 71):
        c = load_case(seed)
        X = c.d.X
        rows = json.loads(Path(f"artifacts/diagnosis_v4/{seed}/done.json").read_text())[
            "rows"
        ]
        y = c.d.y[rows]
        w = quantize(c.parent)
        h = exact(X, w[:1]).clip(min=0)
        margins = [bound(h[rows], y, 256, d) for d in (100, 10)]
        h = exact(X, w[:2]).clip(min=0)
        extensions = []
        for k in (0, 2):
            features = np.column_stack((h, X[:, k] * X[:, k + 1]))
            req = dict(zip(rows, map(int, y)))
            chain = propagate(features, req, c.g)
            status = replay(features, req, c.g, chain)
            extensions.append({"k": k, "status": status, "chain": chain})
        results.append({"seed": seed, "margin": margins, "extensions": extensions})
        print(
            seed,
            [a["status"] for a in margins],
            [a["status"] for a in extensions],
            flush=True,
        )
    atomic(Path("results/discovery/expansion.json"), results)


if __name__ == "__main__":
    main()
