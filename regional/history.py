"""Reconstruct transitions from untouched LR-03 predictions."""

import csv

import numpy as np

from iterative.audit import OUT
from iterative.train import ARMS, ROOT, SEEDS


def run():
    with (OUT / "cells.csv").open() as h:
        rows = {
            (r["seed"], r["task"], r["arch"], r["arm"], int(r["r"])): r
            for r in csv.DictReader(h)
        }
    with open("regional/history.csv", "x") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            ["seed", "task", "arch", "arm", "events", "unique", "atRisk", "netFixed"]
        )
        for seed in SEEDS:
            for t in range(4):
                for a in range(2):
                    with np.load(ROOT / f"{seed}-{t}-{a}" / "development.npz") as f:
                        for arm in ARMS:
                            err = np.stack(
                                [(f[f"{arm}{i}"] > 0) != f["truth"] for i in range(6)]
                            )
                            risk = np.logical_or.accumulate(err)[:-1] & ~err[:-1]
                            again = risk & err[1:]
                            for j, count in enumerate(again.sum(1), 1):
                                assert count == int(
                                    rows[str(seed), str(t), str(a), arm, j]["devAgain"]
                                )
                            w.writerow(
                                [
                                    seed,
                                    t,
                                    a,
                                    arm,
                                    again.sum(),
                                    again.any(0).sum(),
                                    risk.sum(),
                                    err[0].sum() - err[-1].sum(),
                                ]
                            )


if __name__ == "__main__":
    run()
