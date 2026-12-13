from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from depth_boolean import sums
from iteration_audit import read
from minimality import source
from value_study import priors

from reasonforge.core import bits
from reasonforge.memory import atomic
from reasonforge.solver import exact
from reasonforge.training import quantize

OUT = Path("results/mechanism")


def independent(values, j):
    # For each coordinate keep the anchor slice or sum both. Output axis is fixed-mask order.
    n = values.shape[-1].bit_length() - 1
    a = values.reshape(*values.shape[:-1], *([2] * n))
    for i in range(n):
        axis = a.ndim - 1 - i
        a = np.stack((a.sum(axis), a.take((j >> i) & 1, axis)), axis=axis)
    return a.reshape(values.shape)


def analyze(p, y, w, j):
    c = y[j]
    assert c == p[j]
    idx = np.arange(len(p))
    data = np.stack([w, w * (p == c), w * (y == c)])
    table = independent(data, j)
    assert np.array_equal(table, sums(data[:, :, idx ^ j].copy()))
    total, d, t = table
    support = total > 0
    pred = 20 * d >= 19 * total
    semantic = 20 * t >= 19 * total
    ok = support & pred & semantic
    if ok.all(0).any():
        return {"status": "FEASIBLE"}
    cores: list[list[int]] = []
    for k in range(1, len(w) + 1):
        for group in combinations(range(len(w)), k):
            if (
                not any(set(g) <= set(group) for g in cores)
                and not ok[list(group)].all(0).any()
            ):
                cores.append(list(group))
    # Determine optimum via exact ratios and an integer strict-improvement exclusion.
    worst = np.where(support, np.minimum(d, t) / np.maximum(total, 1), -1).min(0)
    m = int(worst.argmax())
    alpha = min(
        Fraction(int(x), int(z)) for x, z in zip(np.minimum(d, t)[:, m], total[:, m])
    )
    assert (
        not (np.minimum(d, t) * alpha.denominator > total * alpha.numerator)
        .all(0)
        .any()
    )
    event = ((idx ^ j) & m) == 0
    assert np.array_equal(data[:, :, event].sum(2), table[:, :, m])
    same = idx % 256 == j % 256
    candidates = (w[-1] > 0) & (p == c) & (y == c)
    choices = np.flatnonzero(candidates & same)
    if not len(choices):
        choices = np.flatnonzero(candidates)
    witness = None
    if len(choices):
        u = int(choices[0])
        ids = [j, u]
        assert (
            (w[:, ids].sum(1) > 0).all() and np.all(p[ids] == c) and np.all(y[ids] == c)
        )
        witness = {
            "other": u,
            "same_source": bool(same[u]),
            "mass": w[:, ids].sum(1).tolist(),
        }
    return {
        "status": "INFEASIBLE",
        "cores": cores,
        "best": str(alpha),
        "mask": m,
        "truth_only": int((semantic & support).all(0).sum()),
        "decision_only": int((pred & support).all(0).sum()),
        "strict_counts": [
            int(z.sum())
            for z in [
                support[-1],
                (pred & support)[-1],
                (semantic & support)[-1],
                ok[-1],
            ]
        ],
        "strict_correct_same_source": int((same & candidates).sum()),
        "two_clauses": witness,
    }


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    raw = bits(14)
    y = (raw[:, 0] & raw[:, 1]) | (raw[:, 2] & raw[:, 3])
    a = (raw[:, 8:11].sum(1) >= 2) != y
    b = (raw[:, 11:].sum(1) >= 2) != y
    w = np.stack(
        [
            priors()[0][a.astype(int) + 2 * b + 4 * raw[:, 7]],
            np.ones(len(y), int),
            1 + 20 * (a & b),
            a & b,
        ]
    )
    cache = {}
    rows = []
    for r in read("results/depth/support.json"):
        key = r["seed"], r["arch"]
        if key not in cache:
            info, net, _ = source(*key)
            cache[key] = exact(raw[:, info["perm"]], quantize(net)).argmax(1)
        row = analyze(cache[key], y, w, r["source"])
        assert row["status"] == r["status"]
        rows.append({**{k: r[k] for k in ("arch", "seed", "source")}, **row})
    atomic(OUT / "obstructions.json", rows)
