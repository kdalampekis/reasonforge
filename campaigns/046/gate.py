import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from core import arms, root


def folder(b):
    return root / ("factor-retry-1" if b == 1 else f"factor-{b}")


def gate():
    scores = np.full((4, 8, 16, 2, 5), np.nan)
    costs = scores.copy()
    for b in range(1, 5):
        path = folder(b)
        with gzip.open(path / "panels.csv.gz", "rt") as f:
            for row in csv.DictReader(f):
                if [row[k] for k in ("radius", "n", "mode", "k")] != [
                    "3",
                    "128",
                    "le",
                    "2",
                ]:
                    continue
                for j, a in enumerate(arms):
                    if row["order"] + row["support"] == ("ADA" if j == 3 else a[:2]):
                        i = int(row["i"])
                        scores[b - 1, i // 16, i % 16, int(row["r"]), j] = float(
                            row["y" + a[-1]]
                        )
        with (path / "private.csv").open() as f:
            for row in csv.DictReader(f):
                if int(row["cap"]):
                    continue
                i = int(row["i"])
                key = b - 1, i // 16, i % 16, int(row["r"]), arms.index(row["arm"])
                assert (
                    abs(scores[key] - float(row["y"])) <= 1e-12
                    and int(row["rows"]) == 129
                )
                costs[key] = float(row["wall"])
    assert np.isfinite(costs).all()
    hits = scores.mean(3).sum(2).mean(1)
    elapsed = costs.mean((1, 2, 3))
    diff = hits[:, :1] - hits[:, 1:]
    passes = (diff.mean(0) >= 0.25) & ((diff > 0).sum(0) >= 3)
    dominates = (
        (diff <= 0)
        & (elapsed[:, 1:] <= elapsed[:, :1])
        & ((diff < 0) | (elapsed[:, 1:] < elapsed[:, :1]))
    ).all(0) & (diff.mean(0) < 0)
    result = {
        "arms": arms,
        "hits": hits.tolist(),
        "ns": elapsed.tolist(),
        "gain": diff.mean(0).tolist(),
        "wins": (diff > 0).sum(0).tolist(),
        "pass": passes.tolist(),
        "dominates": dominates.tolist(),
        "eligible": bool(passes.all()),
    }
    (Path(sys.argv[1]) / "gate.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    gate()
