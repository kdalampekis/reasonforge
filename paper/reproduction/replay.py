"""Reconstruction from floating point parents, without project or torch imports."""

import csv
from fractions import Fraction as Q
from itertools import combinations
from math import lcm
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng
SEEDS = range(101, 121)
ARCH = ("deep", "original")
MASKS = [sum(1 << i for i in c) for k in range(4) for c in combinations(range(14), k)]


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def table(name, rows):
    with (ROOT / f"{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def bits(ids):
    return (np.asarray(ids)[:, None] >> np.arange(14)) & 1


def inputs(seed, archive):
    # Reconstruct allocation from the truth table over source IDs alone.
    labels = np.array([int(i & 3 == 3 or i & 12 == 12) for i in range(256)])
    split = rng(101)
    train: list[int] = []
    repair: list[int] = []
    for label in (0, 1):
        ids = split.permutation(np.where(labels == label)[0])
        a, b = len(ids) // 2, 7 * len(ids) // 10
        train.extend(ids[:a])
        repair.extend(ids[a:b])

    def codes(i):
        return [(i >> j & 7).bit_count() >= 2 for j in (8, 11)]

    g = rng(seed)
    perm = g.permutation(14)
    assert np.array_equal(archive[f"{seed}/perm"], perm)
    p = np.zeros(16384)
    for i in train:
        for v in range(64):
            j = int(i) + 256 * v
            a, b = codes(j)
            p[j] = (0.97 if a == labels[i] else 0.03) * (
                0.97 if b == labels[i] else 0.03
            )
    assert np.array_equal(
        g.choice(len(p), 4096, p=p / p.sum()), archive[f"{seed}/train"]
    )
    aligned = sorted(
        int(i) + v * 256
        for i in repair
        for v in range(64)
        if codes(v * 256) == [labels[i]] * 2
    )
    assert len(aligned) == 800
    return perm, np.array(aligned), labels[np.array(aligned) % 256]


def classifier(archive, seed, arch):
    layers = []
    bound = 1
    for j in range(4 if arch == "deep" else 3):
        w, b = [
            np.rint(256.0 * archive[f"{seed}/{arch}/{2 * j}.{key}"]).astype(np.int64)
            for key in ("weight", "bias")
        ]
        bound = bound * int(abs(w).sum(1).max()) + 256**j * int(abs(b).max())
        assert bound < 2**63
        layers.append((w.T, b * 256**j))

    def predict(x):
        for i, (w, b) in enumerate(layers):
            x = x @ w + b
            if i < len(layers) - 1:
                x = np.maximum(0, x)
        return (x[:, 1] > x[:, 0]).astype(int)

    return predict


def minimal(mask, flips):
    sub = (mask - 1) & mask
    while sub:
        if sub in flips:
            return False
        sub = (sub - 1) & mask
    return True


def replay(archive):
    records = []
    strata = []
    for seed in SEEDS:
        perm, aligned, y = inputs(seed, archive)
        models = {a: classifier(archive, seed, a) for a in ARCH}
        ok = np.logical_and.reduce(
            [f(bits(aligned)[:, perm]) == y for f in models.values()]
        )
        eligible = rng(seed + 310).permutation(aligned[ok])
        assert np.array_equal(eligible, archive[f"{seed}/eligible"])
        unique: dict[int, int] = {}
        for v in eligible:
            unique.setdefault(int(v) % 256, int(v))
        anchors = list(unique.values())[:16]
        assert len(anchors) == 16 and np.array_equal(
            anchors, archive[f"{seed}/centers"]
        )
        # Apply edits directly in model coordinates. Decode only after nomination.
        delta = bits(MASKS)
        raw = delta @ (1 << perm)
        lookup = dict(zip(MASKS, map(int, raw)))
        for arch, model in models.items():
            order, control = rng(seed + 510), rng(seed + 710)
            for x in anchors:
                decisions = model(bits([x])[:, perm] ^ delta)
                flips = [MASKS[i] for i in np.where(decisions != decisions[0])[0]]
                membership = set(flips)
                mins = [i for i in flips if minimal(i, membership)]
                a = b = None
                if mins:
                    a = int(order.permutation(mins)[0])
                    b = int(
                        control.choice(
                            [i for i in flips if i.bit_count() == a.bit_count()]
                        )
                    )

                def valid(i, lookup=lookup):
                    return int(i is not None and lookup[i] & 255 == 0)

                def target(i, x=x, lookup=lookup):
                    return "" if i is None else str(x ^ lookup[i])

                m = r = Q(0)
                for k in (1, 2, 3):
                    f = [i for i in flips if i.bit_count() == k]
                    u = [i for i in mins if i.bit_count() == k]
                    vf, vu = sum(map(valid, f)), sum(map(valid, u))
                    weight = Q(len(u), len(mins) or 1)
                    left = Q(vu, len(mins) or 1)
                    right = weight * Q(vf, len(f) or 1)
                    m += left
                    r += right
                    strata.append(
                        {
                            "arch": arch,
                            "seed": seed,
                            "source": x,
                            "k": k,
                            "F": len(f),
                            "M": len(u),
                            "valid_F": vf,
                            "valid_M": vu,
                            "weight": weight,
                            "gap": left - right,
                        }
                    )
                records.append(
                    {
                        "arch": arch,
                        "seed": seed,
                        "source": x,
                        "minimal": target(a),
                        "matched": target(b),
                        "minimal_hit": valid(a),
                        "matched_hit": valid(b),
                        "expected": m,
                        "reference": r,
                        "size": a.bit_count() if a else 0,
                        "matched_minimal": int(b in mins),
                        "same": int(a is not None and a == b),
                    }
                )
    return records, strata


def infer(arch, metric, d):
    # Exact enumeration using arbitrary precision integer sums.
    scale = lcm(*(v.denominator for v in d))
    ints = [int(v * scale) for v in d if v]
    sums = [0]
    for v in ints:
        sums = [z + v for z in sums] + [z - v for z in sums]
    t = abs(sum(ints))
    p = sum(abs(z) >= t for z in sums) / len(sums)
    samples = rng(390).choice(np.array(d, float), (50000, 20))
    lo, hi = np.quantile(samples.mean(1), [0.025, 0.975])
    return {
        "arch": arch,
        "metric": metric,
        "n": len(d),
        "positive": sum(v > 0 for v in d),
        "negative": sum(v < 0 for v in d),
        "exact_mean": sum(d) / 20,
        "effect": float(sum(d) / 20),
        "lo": lo,
        "hi": hi,
        "p": p,
        "holm": "",
    }


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    with np.load(ROOT / "parents.npz", allow_pickle=False) as data:
        rows, strata = replay(data)
    key = lambda r: (r["arch"], int(r["seed"]), int(r["source"]))
    old = read("anchors")
    assert len(set(map(key, old))) == len(rows) == 640
    for new, ref in zip(sorted(rows, key=key), sorted(old, key=key), strict=True):
        for k, value in ref.items():
            if k in ("expected", "reference"):
                assert abs(float(new[k]) - float(value)) < 1e-12
            else:
                assert str(new[k]) == value, (new, k, value)
    seeds = []
    stats = []
    for arch in ARCH:
        subset = [r for r in rows if r["arch"] == arch]
        for seed in SEEDS:
            group = [r for r in subset if r["seed"] == seed]
            totals = {
                k: sum(r[k] for r in group)
                for k in (
                    "expected",
                    "reference",
                    "minimal_hit",
                    "matched_hit",
                    "matched_minimal",
                    "same",
                )
            }
            seeds.append(
                dict(
                    arch=arch,
                    seed=seed,
                    **totals,
                    empty=sum(r["size"] == 0 for r in group),
                )
            )
        for left, right in [("expected", "reference"), ("minimal_hit", "matched_hit")]:
            d = [Q(r[left] - r[right]) for r in seeds if r["arch"] == arch]
            stats.append(infer(arch, left, d))
        print(
            arch,
            {
                k: float(sum(s[k] for s in seeds if s["arch"] == arch))
                for k in (*totals, "empty")
            },
        )
        for k in (1, 2, 3):
            part = [r for r in strata if r["arch"] == arch and r["k"] == k]
            print(
                k,
                sum(r["M"] > 0 for r in part),
                sum(0 < r["M"] < r["F"] for r in part),
                float(sum(r["gap"] for r in part) / 20),
            )
    family = {
        (int(row["seed"]), row["method"]): Q(round(float(row["shift"]) * 816), 816)
        for row in read("family")
    }
    stats.append(
        infer(
            "deep",
            "shift",
            [family[s, "pool_preserve"] - family[s, "pool_mean"] for s in SEEDS],
        )
    )
    first, second = sorted([stats[0], stats[-1]], key=lambda r: r["p"])
    first["holm"] = min(1, 2 * first["p"])
    second["holm"] = max(first["holm"], second["p"])
    reported = read("reported")
    assert len(reported) == 5
    for ref in reported:
        (row,) = [
            s for s in stats if (s["arch"], s["metric"]) == (ref["arch"], ref["metric"])
        ]
        for k in ("effect", "lo", "hi", "n", "positive", "negative", "p", "holm"):
            if ref[k] == "":
                assert row[k] == ""
            else:
                assert abs(float(ref[k]) - row[k]) < 1e-12, (k, ref, row)
    for name, output in [
        ("audit", rows),
        ("sizes", strata),
        ("seeds", seeds),
        ("statistics", stats),
    ]:
        table(name, output)
    print("PASS: 40 networks, 640 slots, 5 contrasts")


if __name__ == "__main__":
    main()
