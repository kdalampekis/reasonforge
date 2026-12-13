import hashlib
import math
from collections import Counter

import numpy as np


def minimal(f):
    small: set[int] = set()
    for m in sorted(f, key=int.bit_count):
        if not any(m & v == v for v in small):
            small.add(m)
    return small


def neighbors(m):
    while m:
        b = m & -m
        yield b
        m -= b


def lattice(masks, pred, d):
    f = {int(m) for m, p in zip(masks, pred, strict=True) if p != pred[0]}
    small = minimal(f)
    faces = Counter(m ^ b for m in f for b in neighbors(m))
    stability = {m: sum(faces[m ^ b] - 1 for b in neighbors(m)) for m in f}
    groups = []
    for k in range(1, 4):
        a = frozenset(m for m in f if m.bit_count() == k)
        u = a & small

        def top(pool, reverse=False, st=stability):
            if not pool:
                return pool
            q = (min if reverse else max)(st[m] for m in pool)
            return frozenset(m for m in pool if st[m] == q)

        groups.append([a, u, top(a), top(u), top(a, True)])
    # Placebo: recover the same uniform universe from flags stripped of membership.
    transcript = [
        (int(m), int(p), int(m) in small) for m, p in zip(masks, pred, strict=True)
    ]
    for k, g in enumerate(groups, 1):
        assert g[0] == {
            m for m, p, _ in transcript if p != pred[0] and m.bit_count() == k
        }
    return groups, hashlib.sha256(str(transcript).encode()).hexdigest()


def score(groups, valid, clean, d):
    out: dict = {"clean": int(clean)}
    vals = []
    for k, g in enumerate(groups, 1):
        a, m = g[:2]
        n, u = len(a), len(m)
        v, t = len(a & valid), len(m & valid)
        probs = [len(pool & valid) / max(1, len(pool)) * int(clean) for pool in g]
        vals.append(probs)
        for key, val in zip(
            ["F", "M", "V", "T", "U", "min", "stable", "both", "reverse"],
            [n, u, v, t, *probs],
            strict=True,
        ):
            out[f"{key}{k}"] = val
        out[f"base{k}"] = sum(i.bit_count() == k for i in valid) / math.comb(d, k)
        out[f"oracle{k}"] = int(clean and v > 0)
        out[f"nullvar{k}"] = (
            v * (n - v) * (n - u) / (u * n * n * (n - 1)) if u and n > 1 else 0.0
        )
        out[f"penalty{k}"] = -probs[0] if not u else 0
        enrich = (
            (1 - u / n) * (t / u - (v - t) / (n - u)) * int(clean) if 0 < u < n else 0.0
        )
        out[f"enrich{k}"] = enrich
        assert abs(probs[1] - probs[0] - enrich - out[f"penalty{k}"]) < 1e-12
        if u:
            out[f"hypergeom{k}"] = [
                math.comb(v, j) * math.comb(n - v, u - j) / math.comb(n, u)
                for j in range(u + 1)
            ]
    for law, counts in [
        ("K", [1, 1, 1]),
        ("F", [len(g[0]) for g in groups]),
        ("M", [len(g[1]) for g in groups]),
    ]:
        w = np.array(counts) / max(1, sum(counts))
        for j, key in enumerate(["U", "min", "stable", "both", "reverse"]):
            out[law + key] = float(w @ np.array(vals)[:, j])
            out[law + key + "Skip"] = float(
                1 - sum(w[i] for i, g in enumerate(groups) if clean and g[j])
            )
        out[law + "interaction"] = (
            out[law + "both"] - out[law + "stable"] - out[law + "min"] + out[law + "U"]
        )
    out["short"] = next((p[0] for g, p in zip(groups, vals, strict=True) if g[0]), 0.0)
    out["exists"] = int(clean and any(g[0] & valid for g in groups))
    out["lost"] = int(out["exists"] and not any(g[1] & valid for g in groups))
    out["H1"] = out["Kmin"] - out["KU"]
    out["H2"] = out["Kmin"] - out["Kstable"]
    return out
