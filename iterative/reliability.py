"""Descriptive reliability under uniform fixed-tag completions."""

import json

import numpy as np

from iterative.audit import save
from iterative.extension import (
    bits,
    evidence,
    inputs,
    net,
    replay,
    restore,
    root,
    seeds,
)


def audit(panel, seed, arch):
    src = root(panel) / f"{seed}-{arch}"
    q, x, y = inputs(seed)
    m = net(16 + (panel == "new"), arch)
    restore(m, src, "parent")
    p = replay(m, bits(q, m[0].in_features))[0] > 0
    f, _ = evidence(x, y, p.astype(float))
    rows = []
    for i, (sr, nr) in zip(x, f, strict=True):
        edits = np.arange(256)
        terms = (edits[:, None] & sr) == 0
        matches = y[i ^ edits] == p[i]
        rates = matches @ terms.astype(float) / terms.sum(0)
        flips = np.asarray(nr, dtype=int)
        assert np.all(p[i ^ flips] != p[i])
        invariant = y[i ^ flips] == y[i]
        nuisance = (flips & 15) == 0
        assert np.all(invariant[nuisance])
        rows.append(
            {
                "panel": panel,
                "seed": seed,
                "arch": arch,
                "anchor": i,
                "correct": int(p[i] == y[i]),
                "terms": len(sr),
                "valid": (rates == 1).sum(),
                "termReliability": rates.mean(),
                "completeReliability": matches[terms.any(1)].mean(),
                "contrasts": len(nr),
                "invariant": invariant.sum(),
                "nuisance": nuisance.sum(),
                "biased": int(nuisance.any()),
                "nuisanceRadius": min(
                    (int(v).bit_count() for v in flips[nuisance]), default=5
                ),
            }
        )
    logs = json.loads((src / "logs.json").read_text())
    assert all(
        logs[k]["batches"] == logs["fresh"]["batches"] for k in ("two", "complete")
    )
    return rows


if __name__ == "__main__":
    save(
        "reliability",
        [
            r
            for panel in ("dev", "new")
            for seed in seeds(panel)
            for a in range(2)
            for r in audit(panel, seed, a)
        ],
    )
