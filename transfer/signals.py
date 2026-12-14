"""Compile intervention plans and train-only semantic obligations."""

from fractions import Fraction

import numpy as np

from reasonforge.probability.circuits import (
    compile_arithmetic_circuit,
    compile_sdd,
    learn_psdd,
    weighted_model_count,
)
from transfer.diagnostics import coverage, signatures


def distribution(codes):
    counts = np.bincount(codes, minlength=16)
    p = learn_psdd(compile_sdd(np.ones(16)), counts, 1)
    ac = compile_arithmetic_circuit(p)
    mass = np.array(
        [float(ac.evaluate({k: i >> k & 1 for k in range(4)})[0]) for i in range(16)]
    )
    assert np.allclose(mass, (counts + 1) / 32)
    return counts, mass, ac


def pickgroup(sr, nr, sets, pair):
    selected: list[int] = []
    for ids in sets:
        scores = np.zeros(len(ids))
        for flags in (sr, nr):
            scores += flags[ids][:, ~flags[selected].any(0)].sum(1)
        if pair and sr.shape[1] > 1:
            i, j = np.triu_indices(sr.shape[1], 1)
            v = 2 * sr[ids][:, i] + sr[ids][:, j]
            new = np.ones_like(v, bool)
            for prev in selected:
                new &= v != (2 * sr[prev, i] + sr[prev, j])
            scores += new.sum(1)
        scores[np.isin(ids, selected)] = -np.inf
        selected.append(int(ids[scores.argmax()]))
    return selected


def choose(pool, h, y, z, s, n, grad):
    e = pool ^ h
    sr, nr = signatures(e, s, n)
    u = int(np.bitwise_or.reduce(s))
    flat = signatures(e, [1 << k for k in range(8) if u >> k & 1], [])[0]
    sets = [np.flatnonzero((e & 15) == 0), np.flatnonzero(y[pool] != y[h])] * 2
    want = y[pool] == (z[h] > 0)
    bit = 1 << np.arange(8)
    changes = (e[:, None] & bit) != 0
    delta = z[h ^ bit] - z[h]
    ii, jj = np.triu_indices(8, 1)
    mixed = abs(z[h ^ bit[ii] ^ bit[jj]] - z[h] - delta[ii] - delta[jj])
    error = (z[pool] > 0) != y[pool]
    ranks = {
        "random": np.zeros(len(e)),
        "sparse": -changes.sum(1),
        "gradient": changes @ abs(grad[:8]),
        "mixed": changes @ abs(delta) + (changes[:, ii] & changes[:, jj]) @ mixed,
        "flip": (z[pool] > 0) != (z[h] > 0),
        "verified": error,
        "adversarial": (1 - 2 * y[pool]) * z[pool],
        "minimum": 10 * error - changes.sum(1),
        "necessary": (nr.any(1) == want).astype(int) + (np.isin(e, n) & want),
    }
    for name, inside in [
        ("one", sr[:, 0]),
        ("two", sr[:, :2].any(1)),
        ("complete", sr.any(1)),
        ("union", sr.all(1)),
    ]:
        ranks[name] = inside != want
    plans = {}
    for cap in [4, 1]:
        for name, v in ranks.items():
            if cap == 1 and name not in ("random", "two", "complete"):
                continue
            cols = []
            for ids in sets[:2]:
                ids = ids[np.bitwise_count(e[ids] >> 4) <= cap]
                cols.append(ids[np.argsort(-v[ids].astype(float), kind="stable")[:2]])
            chosen = np.column_stack(cols).ravel()
            if cap == 4:
                plans[name] = chosen
                if name in ("random", "two", "complete"):
                    plans[name + "2"] = chosen[:2]
            else:
                plans[name + "Local"] = chosen
    plans["group"] = pickgroup(sr, nr, sets, False)
    plans["interact"] = pickgroup(sr, nr, sets, True)
    plans["literal"] = pickgroup(flat, ~flat, sets, True)
    assert all(len(set(p)) == len(p) for p in plans.values())
    return {name: pool[v] for name, v in plans.items()}


def make(x, y, z, fams, grad, g, ntags):
    rows = np.arange(256)
    total = len(z)
    weights = {
        k: np.zeros(total)
        for k in [
            "region",
            "balanced",
            "diverse",
            "uncertain",
            "worst",
            "probability",
            "empirical",
            "psdd",
            "smooth",
            "masks",
        ]
    }
    good: list = []
    bad: list = []
    raw = []
    sets: dict = {}
    stats: dict = {}
    vol: dict = {}
    obligations = []
    distributions = [
        distribution((x[x // 256 == tag] >> 4) & 15) for tag in range(ntags)
    ]
    for i, anchor in enumerate(x):
        tag, h = divmod(int(anchor), 256)
        off = tag * 256
        a = rows + off
        s, n = fams[i]
        counts, mass, ac = distributions[tag]
        edits = h ^ rows
        candidates = g.permutation(
            rows[(rows != h) & (((edits & 15) == 0) | (y[a] != y[anchor]))]
        )
        plans = choose(candidates, h, y[a], z[a], s, n, grad[i])
        for k, q in plans.items():
            sets.setdefault(k, []).append(q + off)
            stats.setdefault(k, np.zeros(6, int))[:] += coverage(
                candidates ^ h,
                s,
                n,
                [int(np.flatnonzero(candidates == v)[0]) for v in q],
            )
        for r in s:
            ids = a[(edits & r) == 0]
            assert np.all((z[ids] > 0) == (z[anchor] > 0))
            if r not in vol:
                vol[r] = weighted_model_count(
                    compile_sdd(rows & r == 0), [(Fraction(1, 2), Fraction(1, 2))] * 8
                )
            assert vol[r] == Fraction(len(ids), 256)
            evidence = {j: (h >> (4 + j)) & 1 for j in range(4) if r & (16 << j)}
            code = ids % 256 >> 4
            pr = mass[code]
            assert float(ac.evaluate(evidence)[0]) == pr.sum() / (
                1 << (4 - (r & 15).bit_count())
            )
            b = ids[y[ids] != (z[anchor] > 0)]
            (bad if len(b) else good).append(b if len(b) else ids)
            obligations.append([i, r, len(b), len(ids)])
            w = 1 / (len(s) * len(x))
            for key, prob in [
                ("region", np.ones(len(ids))),
                ("psdd", pr),
                ("empirical", counts[code]),
                ("smooth", counts[code] + 1),
            ]:
                if not prob.sum():
                    prob = np.ones(len(ids))
                weights[key][ids] += w * prob / prob.sum()
            weights["balanced"][g.choice(ids)] += w
            weights["probability"][g.choice(ids, p=pr / pr.sum())] += w
            weights["diverse"][ids[np.bitwise_count(ids ^ anchor).argmax()]] += w
            weights["uncertain"][ids[abs(z[ids]).argmin()]] += w
            weights["worst"][ids[((1 - 2 * y[ids]) * z[ids]).argmax()]] += w
            mask = int(
                sum(1 << int(j) for j in g.choice(8, r.bit_count(), replace=False))
            )
            weights["masks"][a[(edits & mask) == 0]] += w / len(ids)
        raw.append(a[(edits & 15) == 0])
    assert np.allclose(weights["smooth"], weights["psdd"]) and all(
        abs(p.sum() - 1) < 1e-10 for p in weights.values()
    )
    return (
        {k: np.stack(v) for k, v in sets.items()},
        weights,
        [good, bad, raw],
        stats,
        obligations,
    )
