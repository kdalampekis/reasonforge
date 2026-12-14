import csv
from pathlib import Path

import numpy as np

from acquisition.core import ROOT, F, members, primes


def save(name, rows):
    with (Path("openworld") / (name + ".csv")).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def components(err, y):
    remaining = set(err)
    while remaining:
        group = {remaining.pop()}
        stack = list(group)
        while stack:
            a = stack.pop()
            for j in range(6):
                b = a ^ (1 << j)
                if b in remaining and y[a] == y[b]:
                    group.add(b)
                    remaining.remove(b)
                    stack.append(b)
        yield group


def main():
    rows = []
    for path in sorted(ROOT.iterdir()):
        a = np.load(path / "split.npz")
        pool = a["pool"]
        y = F[a["target"]]
        initial = a["z"] > 0
        err = set(pool[initial[pool] != y[pool]])
        found = []
        for mode in ["entropy", "combined"]:
            q = np.load(path / (mode + ".npz"))
            final = q["hist"][-1] > 0
            bad = set(pool[final[pool] != y[pool]])
            hits = err & set(q["u"][8:])
            groups = [g for g in components(err, y) if g & hits]
            zones = [set(members(r, pool)) for r in a["original"]]
            refs = {i for i, g in enumerate(zones) if g & hits}
            covered = set().union(*(zones[i] & err for i in refs))
            residual = sum(bool(zones[i] & err & bad) for i in refs)
            fresh = sum(bool(set(members(r, pool)) & bad) for r in primes(final))
            found.append((refs, hits))
            rows.append(
                {
                    "seed": path.name,
                    "mode": mode,
                    "refuted": len(refs),
                    "hits": len(hits),
                    "components": len(groups),
                    "cells": len(
                        {tuple(i for i, g in enumerate(zones) if x in g) for x in hits}
                    ),
                    "covered": len(covered),
                    "fixedHits": len(hits - bad),
                    "fixedCovered": len(covered - bad),
                    "residual": residual,
                    "finalDefective": fresh,
                    "regressions": len(bad - err),
                    "finalErrors": len(bad),
                    "exclusiveRefs": 0,
                    "exclusiveHits": 0,
                }
            )
        for i in range(2):
            rows[-2 + i]["exclusiveRefs"] = len(found[i][0] - found[1 - i][0])
            rows[-2 + i]["exclusiveHits"] = len(found[i][1] - found[1 - i][1])
    save("prior", rows)
    for key in list(rows[0])[2:]:
        v = np.array([r[key] for r in rows]).reshape(-1, 2)
        print(
            key,
            v.sum(0),
            np.percentile(
                np.random.default_rng(151)
                .choice(v[:, 1] - v[:, 0], (10000, 40))
                .mean(1),
                [2.5, 97.5],
            ),
        )


if __name__ == "__main__":
    main()
