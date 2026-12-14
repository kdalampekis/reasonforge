"""Independent checkpoint, prime-family, label, split and primary-endpoint audit."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
root = Path(sys.argv[1])
tables = Path(sys.argv[2])


def run(file, rows):
    p = torch.load(file, map_location="cpu", weights_only=True)
    x = np.array([[int(i) for i in f"{v:011b}"[::-1]] for v in rows], dtype=np.float64)
    for k in ("0", "2", "4"):
        x = x @ p[k + ".weight"].numpy().T + p[k + ".bias"].numpy()
        if k != "4":
            x = x.clip(min=0)
    return x.ravel()


def oracle(i):
    return int(i % 4 == 3 or (i // 4) % 4 == 3)


def primes(y, i, s, n):
    # Direct enumeration of all assignments sharing each candidate property.
    bad = np.flatnonzero(y != y[i]) ^ i
    good = np.ones(256, bool)
    for q in bad:
        good[disjoint[q]] = False

    def mins(flags):
        return {int(q) for q in np.flatnonzero(flags) if not flags[sub[q]].any()}

    assert set(s) == mins(good)
    assert set(n) == mins(y[np.arange(256) ^ i] != y[i])


ids = np.arange(256)
disjoint = ids[:, None] & ids == 0
sub = [np.flatnonzero(((ids & i) == ids) & (ids != i)) for i in ids]
counts: Counter = Counter()
scores: dict = {}
for d in sorted(root.iterdir()):
    seed, t = map(int, d.name.split("-"))
    train = np.load(d / "train.npz")
    test = np.load(d / "evaluation.npz")
    x = train["x"]
    tags = sorted(set(x // 256))
    assert len(set(x)) == 64 and set(tags) == set(train["tags"][:4])
    assert len(set(test["ids"])) == 512 and set(test["ids"] // 256) == set(
        train["tags"][-2:]
    )
    assert not set(tags) & set(test["ids"] // 256)
    labels = np.array([oracle(i) for i in test["ids"]])
    assert np.array_equal(labels, test["y"])
    assert np.array_equal(train["y"], [oracle(i) for i in x])
    metrics = json.loads((d / "metrics.json").read_text())
    menus = json.loads((d / "menus.json").read_text())
    assert len(metrics) == 16
    for name, vals in metrics.items():
        full = (
            run(d / f"{name}.pt", [256 * v + q for v in tags for q in ids]).reshape(
                4, 256
            )
            > 0
        )
        assert np.array_equal(full, np.load(d / f"{name}.npy") > 0)
        pred = run(d / f"{name}.pt", test["ids"]) > 0
        assert np.array_equal(pred, test[name] > 0)
        score = np.mean(pred == labels)
        assert score == vals[0]
        scores[seed, t, name] = score
        fam = json.loads((d / f"{name}.json").read_text())
        assert len(fam) == 64
        for i, (s, n) in zip(x, fam, strict=True):
            primes(full[tags.index(i // 256)], i % 256, s, n)
            counts["families"] += 1
        counts["models"] += 1
        if name == "parent":
            before = full
            assert all(before[tags.index(i // 256), i % 256] == oracle(i) for i in x)
        if name in train:
            rows = train[name]
            assert rows[:, 1].sum() == 64 and len(rows) == 128
            for slot, row in enumerate(rows):
                q, y, j, src, mask, wrong, outside, flip, exact, want = row
                assert j == slot // 2 and menus[slot][0] == src
                assert q == x[j] ^ mask and oracle(q) == y == oracle(x[src])
                assert (q & ~240) == (x[src] & ~240)
                assert y == oracle(x[j]) ^ (slot % 2)
                if name not in ("counter", "single"):
                    assert mask in menus[slot][1:]
                hit = before[tags.index(q // 256), q % 256]
                assert (hit != y) == wrong and (hit != oracle(x[j])) == flip
                counts["slots"] += 1
            if name in ("one", "two", "union", "necessary", "verified", "random"):
                counts[name + " changed"] += int(
                    (rows[:, 0] != train["complete"][:, 0]).sum()
                )
            if name == "complete":
                counts["outside unchanged"] += int((rows[:, 6] > rows[:, 7]).sum())
                counts["inside changed target"] += int((rows[1::2, 6] == 0).sum())
                counts["outside"] += int(rows[:, 6].sum())
                counts["preferences missed"] += int((rows[:, 6] != rows[:, 9]).sum())
                counts["menu fallback"] += sum(
                    not any(
                        all(mask & s for s in sr) == bool(want) for mask in menu[1:]
                    )
                    for (_, _, j, _, _, _, _, _, _, want), menu in zip(
                        rows, menus, strict=True
                    )
                    for sr in [json.loads((d / "parent.json").read_text())[j][0]]
                )
assert (
    counts["models"] == 512 and counts["slots"] == 49152 and counts["families"] == 32768
)
assert counts["preferences missed"] == counts["menu fallback"]
with (tables / "primary.csv").open() as f:
    for row in csv.DictReader(f):
        tasks = {"E01": [0], "E02": [0, 1, 2, 3], "E03": [1, 2, 3], "E04": [1, 2, 3]}[
            row["study"]
        ]
        v = [
            100
            * np.mean(
                [scores[s, t, row["arm"]] - scores[s, t, row["against"]] for t in tasks]
            )
            for s in range(4701, 4709)
        ]
        assert abs(np.mean(v) - float(row["pp"])) < 1e-10
        assert np.allclose(v, [float(row[str(i)]) for i in range(4701, 4709)])
print(json.dumps(counts, indent=2))
