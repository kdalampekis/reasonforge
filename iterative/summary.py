"""Seed-paired comparisons. Input order is fixed by audit.cell."""

import csv

import numpy as np

from iterative.audit import ARMS, OUT, SEEDS, save


def summarize():
    with (OUT / "cells.csv").open() as file:
        data = list(csv.DictReader(file))
    stats = {}
    means = []
    blocks = []
    for arm in ARMS:
        rows = [v for v in data if v["arm"] == arm]
        assert [
            (int(v["seed"]), int(v["task"]), int(v["arch"]), int(v["r"])) for v in rows
        ] == [
            (s, t, a, r)
            for s in SEEDS
            for t in range(4)
            for a in range(2)
            for r in range(6)
        ]
        cols = {
            k: np.array([float(v[k]) for v in rows]).reshape(8, 4, 2, 6)
            for k in list(rows[0])[5:]
        }
        for r in range(6):
            means.append(
                {
                    "arm": arm,
                    "r": r,
                    **{k: w[..., r].mean() for k, w in cols.items()},
                    "sd": cols["shift"][..., r].mean((1, 2)).std(ddof=1),
                }
            )
        shift = cols["shift"]
        assert np.allclose(
            np.diff(shift),
            100 * (cols["devFixed"] - cols["devRegressed"])[..., 1:] / 1024,
        )
        stats[arm] = {
            "path": shift[..., 1:].mean(-1),
            "final": shift[..., 5],
            "clean": cols["clean"][..., 5],
            "late": shift[..., 5] - shift[..., 1],
            "again": cols["devAgain"].sum(-1),
        }
        for i, s in enumerate(SEEDS):
            blocks.append(
                {
                    "arm": arm,
                    "seed": s,
                    **{k: w[i].mean() for k, w in stats[arm].items()},
                }
            )
    save("means", means)
    save("blocks", blocks)
    draws = np.random.default_rng(7300).integers(8, size=(20000, 8))
    results = []
    for arm, ref in [
        ("reason", "fresh"),
        ("reason", "shuffle"),
        ("reason", "random"),
        ("fresh", "static"),
        ("fresh", "random"),
        ("fresh", "scratch"),
        ("fresh", "continue"),
        ("shuffle", "fresh"),
    ]:
        for k, w in stats[arm].items():
            diff = w - stats[ref][k]
            v = diff.mean((1, 2))
            low, high = np.percentile(v[draws].mean(1), [2.5, 97.5])
            results.append(
                {
                    "arm": arm,
                    "ref": ref,
                    "metric": k,
                    "mean": v.mean(),
                    "low": low,
                    "high": high,
                    "positive": (v > 0).sum(),
                    "relu": diff[:, :, 0].mean(),
                    "tanh": diff[:, :, 1].mean(),
                }
            )
    save("paired", results)

    def passes(ref):
        path, final = [
            row for row in results if row["arm"] == "reason" and row["ref"] == ref
        ][:2]
        return path["mean"] >= 2 and path["low"] > 0 and final["mean"] > 0

    print(
        "Screen",
        bool(
            passes("fresh")
            and passes("shuffle")
            and stats["reason"]["clean"].mean() >= float(str(means[0]["clean"])) - 2
        ),
    )


if __name__ == "__main__":
    summarize()
