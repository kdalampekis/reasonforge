"""Descriptive first recorded crossing. No interpolation between readouts."""

import csv

import numpy as np

from reuse.core import OUT
from reuse.results import read

a = read("probe8")
with (OUT / "crossings.tsv").open("w") as f:
    w = csv.writer(f, delimiter="\t", lineterminator="\n")
    w.writerow(["seed", "mode", "task", "contexts", "first_update"])
    for row in a[a.t == 0]:
        b = a[
            (a.mode == row.mode)
            & (a.seed == row.seed)
            & (a.task == row.task)
            & (a.n == row.n)
        ]
        assert np.array_equal(b.t, [0, 5, 20, 40])
        ok = b.t[b.error <= 0.2]
        w.writerow(
            [row.seed, row.mode, row.task, row.n, ok[0] if len(ok) else "unreached"]
        )
