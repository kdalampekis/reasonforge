"""Locked development audit, disjoint from the training program."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from iterative.train import (
    ARMS,
    ROOT,
    SEEDS,
    bits,
    choose,
    domain,
    generate,
    lookup,
    net,
    replay,
)
from learning.pilot import shortcut
from transfer.verify import check_families, tabulate

OUT = Path("iterative")


def save(name, rows):
    with (OUT / f"{name}.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def transitions(now, prev, seen):
    new = now & ~prev
    return [int(u.sum()) for u in (now, prev & ~now, new, new & ~seen, new & seen)]


def cell(seed, t, a):
    d = ROOT / f"{seed}-{t}-{a}"
    q, x, y = domain(seed, t)
    logs = json.loads((d / "history.json").read_text())
    tags = generate(seed, t)[0][-4:]
    ids = (tags[:, None] * 256 + np.arange(256)).ravel()
    assert not np.intersect1d(q >> 8, ids >> 8).size
    truth = lookup(ids)
    s = shortcut(t, ids)
    idx = np.arange(1024).reshape(4, 16, 16).transpose(0, 2, 1).reshape(64, 16)
    match = s[idx] == truth[idx]

    def law(rate):
        return np.where(
            match,
            rate / match.sum(1, keepdims=True),
            (1 - rate) / (~match).sum(1, keepdims=True),
        )

    m = net(16, a)
    base = logs["fresh0"]
    orig = np.array(base["z"]) > 0
    orig_terms = [(i, k) for i, (sr, _) in enumerate(base["family"]) for k in sr]
    ii, kk = np.array(orig_terms).T
    result = []
    outputs = {"ids": ids, "truth": truth}
    for arm in ARMS:
        used: set[int] = set()
        for r in range(6):
            key = f"{arm}{r}"
            h = logs[key]
            file = key if r else ("init" if arm == "scratch" else "parent")
            m.load_state_dict(torch.load(d / f"{file}.pt", weights_only=True))
            z, _ = replay(m, bits(q, 16))
            assert np.array_equal(z, h["z"])
            p = z > 0
            f = h["family"]
            check_families(f, x, p)
            suff = tabulate(p[x[:, None] ^ np.arange(256)] != orig[x, None])[:, ::-1]
            assert arm == "scratch" or r or suff[ii, kk].all()
            v, _ = replay(m, bits(ids, 16))
            outputs[key] = v
            ok = (v > 0) == truth
            err = ~ok
            bad = p != y
            if r == 0:
                prev = seen = err
                old = ever = bad
            row = {
                "seed": seed,
                "task": t,
                "arch": a,
                "arm": arm,
                "r": r,
                "shift": 100 * ok.mean(),
                "clean": 100 * (ok[idx] * law(0.94)).sum() / 64,
                "reverse": 100 * (ok[idx] * law(0.06)).sum() / 64,
                "worst": 100
                * min(
                    ok[(s == i) & (truth == j)].mean()
                    for i in range(2)
                    for j in range(2)
                ),
                "vary": 100 * np.ptp((v[idx] > 0).astype(int), axis=1).mean(),
                "needed": 100 * np.mean([all(k & 240 for k in sr) for sr, _ in f]),
                "kept": suff[ii, kk].sum(),
                "total": len(ii),
                "terms": sum(len(sr) for sr, _ in f),
            }
            for prefix, values in [
                ("dev", transitions(err, prev, seen)),
                ("train", transitions(bad, old, ever)),
            ]:
                row.update(
                    {
                        prefix + k: n
                        for k, n in zip(
                            ["Wrong", "Fixed", "Regressed", "First", "Again"],
                            values,
                            strict=True,
                        )
                    }
                )
            prev, seen = err, seen | err
            old, ever = bad, ever | bad
            batch = np.asarray(h["batch"], dtype=int)
            if r < 5:
                expected = (
                    x
                    if arm == "continue"
                    else logs["fresh0"]["batch"]
                    if arm == "static"
                    else logs[f"fresh{r}"]["batch"]
                    if arm == "scratch"
                    else choose(x, y, p, f, seed, r, arm)
                )
                assert np.array_equal(batch, expected)
                assert len(set(batch)) == 64 and np.array_equal(y[batch], y[x])
                assert len(h["loss"]) == 30
            row.update(
                available=bad[x[:, None] ^ (16 * np.arange(1, 16))].any(1).sum(),
                selected=bad[batch].sum(),
                novel=len(set(batch) - used - set(x)),
                slots=len(batch),
            )
            used.update(batch.tolist())
            row.update({k: h[k] for k in ("explain", "query", "train", "select")})
            result.append(row)
    assert np.array_equal(outputs["static1"], outputs["fresh1"])
    np.savez(d / "development.npz", **outputs)
    return result


if __name__ == "__main__":
    assert (ROOT / "complete").exists()
    assert all(
        (ROOT / f"{s}-{t}-{a}" / "history.json").exists()
        for s in SEEDS
        for t in range(4)
        for a in range(2)
    )
    data = [
        row for s in SEEDS for t in range(4) for a in range(2) for row in cell(s, t, a)
    ]
    save("cells", data)
