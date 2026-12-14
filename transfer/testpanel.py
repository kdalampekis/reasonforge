"""Frozen post-fit inference. Does not generate models or input data."""

import csv
from pathlib import Path

import numpy as np

from transfer.summary import save, summarize


def inference(out):
    with (out / "paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    stats = []
    for row in rows[:4]:
        x = np.array([float(row[f"b{i}"]) for i in range(16)])
        n = np.rint(x * 8192 / 100).astype(int)
        assert np.allclose(x, n * 100 / 8192)
        choices = np.array([0])
        for i in n:
            choices = np.r_[choices + i, choices - i]
        p = np.mean(np.abs(choices) >= abs(n.sum()))
        loo = (x.sum() - x) / 15
        stats.append(
            [
                row["arm"],
                row["control"],
                x.mean(),
                min(x),
                max(x),
                loo.min(),
                loo.max(),
                p,
            ]
        )
    top = 0.0
    for i, r in enumerate(sorted(stats, key=lambda a: a[-1])):
        top = min(1.0, max(top, r[-1] * (4 - i)))
        r.append(top)
    save(out, "tests", "arm control mean min max minLoo maxLoo exact holm", stats)


if __name__ == "__main__":
    out = Path("transfer/independent")
    summarize(
        Path("artifacts/transfer/ind1"),
        out,
        [
            ("legit", k)
            for k in [
                "interact",
                "shuffle",
                "direct",
                "oracle",
                "verified",
                "random",
                "complete",
            ]
        ]
        + [("complete", "two")],
        16,
        6120,
    )
    inference(out)
