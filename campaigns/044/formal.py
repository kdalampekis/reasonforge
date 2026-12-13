"""Finite predicate search. No tensor outside the charged table is queried."""

import math
import time

import numpy as np
from core import Meter, write
from tables import eligible


def minima(hits):
    strict = [m for m in hits if not any(b != m and b & m == b for b in hits)]
    # Independently test every proper subset, including the empty set.
    replay = []
    for m in hits:
        sub = (m - 1) & m
        while sub and sub not in hits:
            sub = (sub - 1) & m
        if sub == 0:
            replay.append(m)
    assert sorted(replay) == sorted(strict) and 0 not in hits
    return strict


def order(allowed, tie, vals):
    seen: list[int] = []
    while len(seen) < len(allowed):
        if len(seen) < 4:
            options = [m for m in allowed if m.bit_count() == 1 and m not in seen]
        else:
            options = []
            for a in sorted(seen, key=lambda j: (-vals[j]["distance"], tie[j])):
                options = [
                    m for m in allowed if m not in seen and (a ^ m).bit_count() == 1
                ]
                if options:
                    break
        seen.append(
            min(options or [m for m in allowed if m not in seen], key=tie.__getitem__)
        )
    return seen


def evaluate(r, e, rows):
    i = r["id"]
    prefix = f"{i}/{e}/"
    v = [rows[prefix + str(m)] for m in range(16)]
    assert all("error" not in a for a in v) and v[0]["pred"] == r["ref"]
    hits = [m for m, t in enumerate(v) if t["pred"] and t["pred"] != v[0]["pred"]]
    valid = [m for m in hits if rows[prefix + "r" + str(m)].get("pred") == v[m]["pred"]]
    missing = [m for m, t in enumerate(v) if not t["pred"]]
    w, h = r["size"]
    dx, dy = math.ceil(w * 0.08), math.ceil(h * 0.08)

    def area(m):
        return (w + dx * (m & 5).bit_count()) * (h + dy * (m & 10).bit_count()) - w * h

    start = time.perf_counter()
    small = minima(hits)
    local = [
        m
        for m in hits
        if all((m ^ (1 << j)) not in hits for j in range(4) if m & (1 << j))
    ]
    cost = time.perf_counter() - start
    tie, tie2 = np.random.default_rng(4402 + i + int(e == "vision")).random((2, 16))
    masks = list(range(1, 16))
    seq = {
        "uniform": sorted(masks, key=tie.__getitem__),
        "cardinality": sorted(masks, key=lambda m: (m.bit_count(), tie[m])),
        "area": sorted(masks, key=lambda m: (area(m), tie[m])),
        "greedy": order(masks, tie, v),
    }
    assert all(sorted(x) == masks for x in seq.values())
    picks = {}
    if hits:
        f = min(small, key=tie.__getitem__)
        picks = {
            "minimal": f,
            "matched": min(
                [m for m in hits if m.bit_count() == f.bit_count()],
                key=tie2.__getitem__,
            ),
            "shortest": min(hits, key=lambda m: (m.bit_count(), tie[m])),
            "uniform": min(hits, key=tie.__getitem__),
            "displacement": min(hits, key=lambda m: (-v[m]["distance"], tie[m])),
            "area": min(hits, key=lambda m: (area(m), tie[m])),
        }
    return {
        "id": i,
        "engine": e,
        "hits": hits,
        "replay": valid,
        "minimal": small,
        "local": local,
        "abstain": missing,
        "picks": picks,
        "order": seq,
        "formal_seconds": cost,
    }


def main():
    z = Meter("tables", 1000)
    assert z.count == len(z.rows) <= 1000
    cases = [evaluate(r, e, z.rows) for r, e in eligible()]
    assert len(cases) == 31
    write("formal", cases)
    print(
        "calls",
        z.count,
        "flips/replay",
        sum(len(c["hits"]) for c in cases),
        sum(len(c["replay"]) for c in cases),
    )
    print("sources with hit", sum(bool(c["hits"]) for c in cases))


if __name__ == "__main__":
    main()
