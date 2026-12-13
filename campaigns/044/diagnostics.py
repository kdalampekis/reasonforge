"""Exploratory tie integration and prefix accounting, no additional queries."""

import math

import numpy as np
from analysis044 import ENG, ci
from core import Meter, load, write


def chance(n, h, k):
    return 1 - math.comb(n - h, k) / math.comb(n, k)


def prefix(v, k):
    # All four singletons, then pairs, then triples, then full mask.
    missed = 1.0
    for size in range(1, 5):
        n = math.comb(4, size)
        h = sum(x.bit_count() == size for x in v)
        missed *= 1 - chance(n, h, min(n, k))
        k = max(0, k - n)
    return 1 - missed


def run():
    data = load("formal")
    rows = Meter("tables", 1000).rows
    report: dict = {}
    for eng in ENG:
        arm = [v for v in data if v["engine"] == eng]
        assert all(v["hits"] == v["replay"] for v in arm)
        rec = {}
        for k in (1, 4, 8, 15):
            u = np.array([chance(15, len(v["hits"]), k) for v in arm])
            c = np.array([prefix(v["hits"], k) for v in arm])
            rec[k] = {
                "expected_uniform": float(u.sum()),
                "expected_cardinality": float(c.sum()),
                "paired": ci(c - u),
            }
        report[eng] = rec
    masks = []
    for v in data:
        key = f"{v['id']}/{v['engine']}/"
        for m in v["local"]:
            fails = [k for k in v["hits"] if k != m and k & m == k]
            assert (not fails) == (m in v["minimal"])
            if fails:
                masks.append(
                    {
                        "id": v["id"],
                        "engine": v["engine"],
                        "mask": m,
                        "strict_subsets": fails,
                    }
                )
        for m in v["hits"]:
            assert rows[key + str(m)]["pred"] == rows[key + "r" + str(m)]["pred"]
    report["false_local"] = masks
    report["review_coverage"] = len({r["id"] for r in data if r["hits"]})
    report["unique_documents"] = len({r["id"] for r in data})
    report["costs"] = {}
    for name, cap in [("tables", 1000), ("extension", 2000)]:
        a = Meter(name, cap).rows
        sel = [r for k, r in a.items() if "/r" in k]
        report["costs"][name] = {
            "replays": len(sel),
            "wall": sum(r["wall"] for r in sel),
        }
    write("diagnostics", report)
    print(report)


if __name__ == "__main__":
    run()
