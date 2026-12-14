"""Secondary budget contrast on the SAME contexts at both budgets."""

import csv

import numpy as np

from mechanisms.analysis import read
from mechanisms.design import ARMS, OUT, ROOT, J

with (OUT / "fixed.tsv").open("w") as f:
    w = csv.writer(f, delimiter="\t", lineterminator="\n")
    w.writerow(
        [
            "seed",
            "count",
            "term",
            "arm",
            "budget",
            "training_exclusive",
            "test_exclusive",
            "accuracy",
        ]
    )
    for row in read("tasks"):
        d = ROOT / str(row["seed"])
        n = row["budget"]
        with np.load(d / "task.npz") as t:
            h = t["h"]
            u = t["tr"] % 256
            v = np.setdiff1d(J, u)
            for m in ARMS:
                with np.load(d / str(n) / (m + ".npz")) as log:
                    p = log["pred"][1]
                    for j, col in enumerate(h.T):
                        solo = col & (h.sum(1) == 1)
                        x = v[solo[v]]
                        w.writerow(
                            [
                                row["seed"],
                                row["count"],
                                j,
                                m,
                                n,
                                solo[u[:n]].sum(),
                                len(x),
                                (0.9 * p[x] + 0.1 * p[x + 256]).mean(),
                            ]
                        )
z = np.genfromtxt(OUT / "fixed.tsv", names=True, encoding="utf8", dtype=None)
for m in ["aug", "combined", "first", "complete"]:
    for n in [32, 64]:
        a = z[(z["arm"] == m) & (z["budget"] == n) & (z["count"] >= 3)]
        print(
            m,
            n,
            np.mean(
                [a["accuracy"][a["seed"] == i].mean() for i in np.unique(a["seed"])]
            ),
            a["accuracy"][(a["seed"] % 2 == 1) & (a["term"] == 0)].mean(),
        )
