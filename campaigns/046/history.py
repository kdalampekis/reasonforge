import csv
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def history():
    old = Path("campaigns/045")
    tables = old / "tables"
    a = read("paper/reproduction/anchors.csv")
    assert len(read(old / "families.csv")) == 79
    assert any(x["commit"] == "6316257" for x in read(old / "chronology.csv"))
    for arch in ["original", "deep"]:
        panel = [x for x in a if x["arch"] == arch]
        assert len(panel) == 320
        print(
            arch,
            len({x["source"] for x in panel}),
            [sum(int(x[k]) for x in panel) for k in ("minimal_hit", "matched_hit")],
            sum(float(x["expected"]) - float(x["reference"]) for x in panel) / 20,
        )
    rows = read(tables / "slots.csv")
    assert (
        len(rows) == 2560
        and sum(int(t["lost"]) for t in rows if t["task"] == "T3") == 147
    )
    assert sum(int(x["lost"]) for x in rows) == 147
    effects = np.zeros((20, 4))
    seen = set()
    for x in rows:
        idx = int(x["block"]) - 1
        seen.add((idx, x["task"], x["arch"], x["u"]))
        for j, (l, r) in enumerate(
            [
                ("Kmin", "KU"),
                ("Kmin", "Kstable"),
                ("exact128", "adaptive128"),
                ("exact0", "adaptive0"),
            ]
        ):
            delta = float(x[l]) - float(x[r])
            assert abs(delta - float(x[f"H{j + 1}"])) < 1e-12
            effects[idx, j] += delta / 8
    assert len(seen) == 2560 and len({u for _, _, _, u in seen}) == 320
    assert (
        np.max(
            abs(effects - np.loadtxt(tables / "blocks.csv", delimiter=",", skiprows=1))
        )
        < 1e-12
    )
    samples = np.random.Generator(np.random.PCG64(45019)).integers(
        0, 20, size=(50000, 20)
    )
    ci = np.quantile(effects[samples].mean(axis=1), [0.025, 0.975], axis=0)
    ps = []
    for j, y in enumerate(effects.T):
        exact = [Fraction(float(t)) for t in y if t]
        # All nonzero contrasts share a sign. Only the two constant signs reach the absolute maximum.
        assert abs(sum(exact)) == sum(map(abs, exact)) and len(exact) == 20
        p = Fraction(2, 2 ** len(exact))
        signs = np.arange(1 << 20)
        totals = sum((1.0 - 2 * ((signs >> i) & 1)) * t for i, t in enumerate(y))
        assert np.mean(abs(totals) >= abs(y.sum()) - 1e-10) == float(p)
        ps.append(p)
        loo = [np.delete(y, i).mean() for i in range(20)]
        test = read(tables / "primary.csv")[j]
        rebuilt = [
            y.mean(),
            y.std(ddof=1),
            *ci[:, j],
            float(p),
            sum(y > 0),
            sum(y < 0),
            float(p),
            min(loo),
            max(loo),
        ]
        assert (
            max(
                abs(float(test[k]) - v)
                for k, v in zip(list(test)[:-1], rebuilt, strict=True)
            )
            < 1e-12
        )
        print(j + 1, rebuilt[:4])
    prev = Fraction(0)
    for n, j in enumerate(sorted(range(4), key=lambda i: ps[i])):
        prev = max(prev, ps[j] * (4 - n))
        assert float(prev) == float(read(tables / "primary.csv")[j]["holm"])
    curve = read("paper/review045/prefixes.csv")
    prior: dict = {}
    for n in (16, 64, 128, 256, 696):
        batch = [x for x in curve if int(x["budget"]) == n]
        assert len(batch) == 5120
        dil = same = covered = 0
        probs = []
        for x in batch:
            key = x["block"], x["slot"], x["rep"]
            a0, g0 = prior.get(key, (0, 0))
            count, g = int(x["pool"]), int(x["valid"])
            assert count - a0 >= g - g0 >= 0
            prior[key] = count, g
            dil += int(g * a0 < g0 * count)
            same += int(count == a0)
            covered += int(g > 0)
            probs.append(g / max(1, count))
        hit = next(
            float(x["hit"])
            for x in read(tables / "frontier.csv")
            if x["policy"] == "exact" and int(x["k"]) == n
        )
        assert math.isclose(np.mean(probs), hit, abs_tol=1e-12)
        print(n, covered, np.mean(probs), dil, same)
