"""Score frozen panels and quantify logical changes on the training domain."""

import csv
import json
import sys

import numpy as np

from iterative.audit import OUT, generate, lookup, save
from iterative.extension import (
    ROOT,
    bits,
    evidence,
    inputs,
    labels,
    net,
    replay,
    restore,
    root,
    seeds,
    shortcut,
)
from iterative.signals import GROUP, OPERATORS
from learning.formal import abstract


def reason_stats(x, f, p, y, old, op, groups):
    q = np.arange(1024)

    def edges(b):
        return np.stack([b != b[q ^ k] for k in [16, 32, 64, 128]], axis=1)

    e = edges(p)
    before = edges(op)
    keep = sum(np.all(p[g] == y[g]) for g in groups)
    new = [0, 0]
    volumes = []
    radius = []
    for i, (sr, nr), (s, n) in zip(x, f, old, strict=True):
        new[0] += len(set(sr) - set(s)) if p[i] == op[i] else len(sr)
        new[1] += len(set(nr) - set(n)) if p[i] == op[i] else len(nr)
        vol = ((np.arange(256)[:, None] & sr) == 0).any(1)
        volumes.append(vol.sum())
        radius.append(min((int(k).bit_count() for k in nr), default=9))
    i = x[0]
    box = (p[:256] == p[i]).reshape([2] * 8)
    pos = np.unravel_index(i, box.shape)
    assert np.array_equal(abstract(box, pos), abstract(box, pos, True))
    return {
        "sufficient": sum(len(s) for s, _ in f),
        "necessary": sum(len(n) for _, n in f),
        "newS": new[0],
        "newN": new[1],
        "volume": np.mean(volumes),
        "radius": np.mean(radius),
        "nuisanceBits": e.any(0).sum(),
        "gained": (e & ~before).sum(),
        "lost": (before & ~e).sum(),
        "switched": ((e & ~before).any(1) & (before & ~e).any(1)).sum(),
        "kept": keep,
        "valid": len(groups),
    }


def score(panel, seed, a):
    d = root(panel) / f"{seed}-{a}"
    logs = json.loads((d / "logs.json").read_text())
    v = np.load(d / "vectors.npz")
    q, x, y = inputs(seed)
    if panel == "dev":
        ids = (generate(seed, 3)[0][-4:, None] * 256 + np.arange(256)).ravel()
        truth = lookup(ids)
    else:
        ids = q + 6 * 256
        truth = labels(seed, ids)
    assert not np.intersect1d(ids >> 8, q >> 8).size
    s = shortcut(3, ids)
    idx = np.arange(1024).reshape(4, 16, 16).transpose(0, 2, 1).reshape(64, 16)
    align = (truth == s)[idx]
    w = np.where(
        align, 0.94 / align.sum(1, keepdims=True), 0.06 / (~align).sum(1, keepdims=True)
    )
    width = 16 + int(panel == "new")
    m = net(width, a)
    out = {}
    rows = []
    cases = [(d, k, k) for k in ["parent", *(k for k in logs if k != "pretrain")]]
    if panel == "dev":
        cases.extend(
            (ROOT / f"{seed}-3-{a}", f"{arm}{r}", f"{arm}Round{r}")
            for arm in ["reason", "fresh", "random", "static"]
            for r in range(1, 6)
        )
    for src, file, k in cases:
        restore(m, src, file)
        z, _ = replay(m, bits(q, width))
        p = z > 0
        f, _groups = evidence(x, y, z)
        pred, h = replay(m, bits(ids, width))
        out[k] = pred
        good = (pred > 0) == truth
        if k == "parent":
            old, op, groups, base = f, p, _groups, good
        entry = logs.get(k, {})
        if entry:
            assert entry["terms"] == sum(len(sr) for sr, _ in f)
        row = dict(
            seed=seed,
            arch=a,
            arm=k,
            shift=100 * good.mean(),
            clean=100 * (w * good[idx]).sum() / 64,
            worst=100
            * min(good[(s == u) & (truth == j)].mean() for u in (0, 1) for j in (0, 1)),
            fixed=(good & ~base).sum(),
            broken=(base & ~good).sum(),
            hidden=h[idx].var(1).mean() / max(1e-15, h.var(0).mean()),
            errors=entry.get("errors", 0),
            active=entry.get("active", 0),
            cpu=entry.get("cpu", 0),
            **reason_stats(x, f, p, y, old, op, groups),
        )
        rows.append(row)
    np.savez(d / "audit.npz", ids=ids, truth=truth, **out)
    comparisons = []
    for k in GROUP + OPERATORS:
        ctrl = k + "_control"
        comparisons.append(
            {
                "seed": seed,
                "arch": a,
                "arm": k,
                "loss": abs(logs[k]["loss"][0] - logs[ctrl]["loss"][0]),
                "grad": np.linalg.norm(v[k + "G"] - v[ctrl + "G"]),
                "delta": np.linalg.norm(v[k + "U"] - v[ctrl + "U"]),
                "disagree": np.mean((out[k] > 0) != (out[ctrl] > 0)),
            }
        )
    return rows, comparisons


def report(panel):
    assert (root(panel) / "done").exists()
    data = []
    geom = []
    for seed in seeds(panel):
        for a in range(2):
            rows, comp = score(panel, seed, a)
            data.extend(rows)
            geom.extend(comp)
    save(panel + "_cells", data)
    save(panel + "_geometry", geom)
    return data


def summarize(panel):
    with (OUT / (panel + "_cells.csv")).open() as h:
        rows = list(csv.DictReader(h))
    means = []
    pairs = []
    vals = {}
    for k in dict.fromkeys(r["arm"] for r in rows):
        g = [r for r in rows if r["arm"] == k]
        assert len(g) == 16
        means.append(
            {
                "arm": k,
                **{col: np.mean([float(r[col]) for r in g]) for col in list(g[0])[3:]},
            }
        )
        vals[k] = np.array([float(r["shift"]) for r in g]).reshape(8, 2)
    draw = np.random.default_rng(8310).integers(8, size=(20000, 8))
    for k, value in vals.items():
        for ref in [
            "fresh",
            "parent",
            "labels",
            k + "_control",
            "reasonRound5",
            "necessary",
            "fallback",
            "reset5",
        ]:
            if ref not in vals or k == ref:
                continue
            v = (value - vals[ref]).mean(1)
            l, u = np.percentile(v[draw].mean(1), [2.5, 97.5])
            pairs.append(
                {
                    "arm": k,
                    "ref": ref,
                    "mean": v.mean(),
                    "low": l,
                    "high": u,
                    "odd": v[::2].mean(),
                    "even": v[1::2].mean(),
                    "positive": (v > 0).sum(),
                }
            )
    save(panel + "_means", means)
    save(panel + "_pairs", pairs)


if __name__ == "__main__":
    report(sys.argv[1])
    summarize(sys.argv[1])
