"""Locked tabulation for historical diagnostics and the independent synthetic panel."""

import csv
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from common import ARCH, POL, ROOT, TASKS

OUT = Path(sys.argv[1])


def save(name, rows):
    with (OUT / f"{name}.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def mean(rows, k):
    return float(np.mean([r[k] for r in rows]))


def interval(x):
    return list(map(float, np.quantile(x, [0.025, 0.975])))


def cluster(rows):
    ids = sorted({int(r["source"]) & 255 for r in rows})
    z = np.zeros((20, len(ids)))
    n = np.zeros_like(z)
    for r in rows:
        i = int(r["seed"]) - 101
        j = ids.index(int(r["source"]) & 255)
        z[i, j] = r["Mmin"] - r["MU"]
        n[i, j] = 1
    g = np.random.default_rng(45020)
    a = g.multinomial(20, [1 / 20] * 20, 50000)
    b = g.multinomial(len(ids), [1 / len(ids)] * len(ids), 50000)
    out = {}
    for label, x, y in [
        ("paired", a, b),
        ("source", np.ones_like(a), b),
        ("parent", a, np.ones_like(b)),
    ]:
        num = ((x @ z) * y).sum(1)
        den = ((x @ n) * y).sum(1)
        out[label] = [interval(16 * num[den > 0] / den[den > 0]), int(sum(den == 0))]
    loo = 16 * (z.sum() - z.sum(0)) / (n.sum() - n.sum(0))
    out["without_one"] = [min(loo), max(loo)]
    return out


def describe(rows):
    out = {}
    for k, v in rows[0].items():
        if (
            isinstance(v, (int, float))
            and k not in ("i", "u", "x", "block")
            and not k.startswith("mask")
        ):
            out[k] = mean(rows, k)
    for law in "KFM":
        for col, control in [
            ("min", "U"),
            ("both", "stable"),
            ("stable", "U"),
            ("both", "min"),
        ]:
            out[law + col + "-" + control] = out[law + col] - out[law + control]
    for l1, l2 in [("K", "F"), ("F", "M"), ("M", "K")]:
        out[l1 + "-" + l2 + "interaction"] = (
            out[l1 + "interaction"] - out[l2 + "interaction"]
        )
    for k in ("1", "2", "3"):
        common = [r for r in rows if r["M" + k] and r["clean"]]
        out["eligible" + k] = len(common)
        out["commonGap" + k] = (
            mean(common, "min" + k) - mean(common, "U" + k) if common else None
        )
    for arm in ("Kmin", "KU", "Kstable"):
        out[arm + "Reject"] = 1 - out[arm + "Skip"] - out[arm]
        out[arm + "GivenClean"] = out[arm] / out["clean"] if out["clean"] else None
        out[arm + "GivenNom"] = (
            out[arm] / (1 - out[arm + "Skip"]) if out[arm + "Skip"] < 1 else None
        )
        out[arm + "Regret"] = sum(out["oracle" + k] for k in "123") / 3 - out[arm]
    return out


def holm(vals):
    high = 0.0
    adj = np.zeros(len(vals))
    for i, j in enumerate(np.argsort(vals)):
        high = min(1, max(high, (len(vals) - i) * vals[j]))
        adj[j] = high
    return adj.tolist()


def history():
    data = json.loads((ROOT / "audit-1/archived.json").read_text())
    out = {}
    for arch in ("deep", "original"):
        rows = [r for r in data if r["arch"] == arch]
        out[arch] = {"cluster": cluster(rows), "metrics": describe(rows)}
        for r in rows:
            assert abs(float(Fraction(r["expected"])) - r["Mmin"]) < 1e-12
    with (ROOT / "archive-1/reported.csv").open() as f:
        tests = list(csv.DictReader(f))
    out["wider5"] = holm([float(r["p"]) for r in tests])
    out["comparable4"] = holm([float(r["p"]) for r in tests[:4]])
    (OUT / "history.json").write_text(json.dumps(out))
    print("historical", [(k, out[k]["cluster"]) for k in ("deep", "original")])


def infer(x):
    a = np.array([0.0])
    for z in x[x != 0]:
        a = np.r_[a + z, a - z]
    p = np.mean(abs(a) >= abs(sum(x)) - 1e-10)
    means = np.random.default_rng(45019).choice(x, (50000, 20)).mean(1)
    wins = int(sum(x > 0))
    loss = int(sum(x < 0))
    m = wins + loss
    sign = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(wins, loss) + 1)) / 2**m)
    leave = (x.sum() - x) / 19
    return {
        "effect": x.mean(),
        "sd": x.std(ddof=1),
        "lo": interval(means)[0],
        "hi": interval(means)[1],
        "p": float(p),
        "wins": wins,
        "losses": loss,
        "sign": sign,
        "leaveMin": min(leave),
        "leaveMax": max(leave),
    }


def summarize(phase, count):
    allrows = []
    snapshots = []
    verified = []
    costs = []
    for j in range(1, count + 1):
        d = ROOT / f"score-{phase}-{j}"
        rows = json.loads((d / "scores.json").read_text())
        verified.append(np.load(ROOT / f"verify-{phase}-{j}/verified.npy").mean(0) * 16)
        for r in rows:
            r["block"] = j
        allrows.extend(rows)
        snaps = np.array(
            [
                json.loads(line)
                for line in (d / "snapshot.jsonl").read_text().splitlines()
            ]
        )
        snapshots.append(snaps)
        for p in range(4):
            for k in (16, 64, 128, 256, 696, 0):
                b = snaps[(snaps[:, 1] == p) & (snaps[:, 3] == k)]
                assert len(b) == 256
                costs.append(
                    {
                        "block": j,
                        "policy": POL[p],
                        "k": k,
                        "n": len(b),
                        "meanCommitted": b[:, 4].mean(),
                        "executed": 1 + b[:, 5].mean(),
                        "cpu_ms": b[:, 6].mean() / 1e6,
                        "wall_ms": b[:, 7].mean() / 1e6,
                        "checks": b[:, 8].mean(),
                        "hit": b[:, 10].mean(),
                        "skip": b[:, 11].mean(),
                        "rejected": 1 - b[:, 10].mean() - b[:, 11].mean(),
                        "late": int(sum(b[:, 4] < b[:, 5])),
                    }
                )
    save("cost", costs)
    details = {}
    coverage = []
    for task in ["all", *TASKS]:
        for arch in ["all", *ARCH]:
            cell = [
                r
                for r in allrows
                if task in ("all", r["task"]) and arch in ("all", r["arch"])
            ]
            details[task + arch] = describe(cell)
            for arm in ("min", "U", "stable"):
                key = "mask" + arm
                hits = [r for r in cell if r[key]]
                coverage.append(
                    {
                        "task": task,
                        "arch": arch,
                        "arm": arm,
                        "slots": len(cell),
                        "clean": sum(r["clean"] for r in cell),
                        "hits": len(hits),
                        "parents": len(
                            {(r["block"], r["task"], r["arch"]) for r in hits}
                        ),
                        "sources": len({r["u"] for r in hits}),
                        "pairs": len({(r["x"], r["x"] ^ r[key]) for r in hits}),
                        "masks": len({r[key] for r in hits}),
                    }
                )
    save("coverage", coverage)
    (OUT / "metrics.json").write_text(json.dumps(details))
    units = []
    for j in range(1, count + 1):
        for task in TASKS:
            for arch in ARCH:
                cell = [
                    r
                    for r in allrows
                    if r["block"] == j and r["task"] == task and r["arch"] == arch
                ]
                units.append(
                    dict(
                        block=j,
                        task=task,
                        arch=arch,
                        **{
                            k: mean(cell, k) * 16
                            for k in [
                                "H1",
                                "H2",
                                "H3",
                                "H4",
                                "Kmin",
                                "KU",
                                "Kstable",
                                "exact128",
                                "adaptive128",
                                "exact0",
                                "adaptive0",
                                "clean",
                            ]
                        },
                    )
                )
    save("parents", units)
    save("nonpositive", [r for r in units if min(r[f"H{i}"] for i in range(1, 5)) <= 0])
    vals = (
        np.array([[r[f"H{i}"] for i in range(1, 5)] for r in units])
        .reshape(count, 8, 4)
        .mean(1)
    )
    assert np.max(abs(vals - np.array(verified))) < 1e-12
    np.savetxt(
        OUT / "blocks.csv", vals, delimiter=",", header="H1,H2,H3,H4", comments=""
    )
    reuse = []
    a = np.vstack(snapshots)
    for p in range(4):
        b = a[a[:, 1] == p]
        curve = [b[b[:, 3] == k, 10].mean() for k in (16, 64, 128, 256, 696)]
        area = np.trapezoid(curve, [16, 64, 128, 256, 696]) / 680
        wall = b[b[:, 3] == 696, 7].mean()
        for k in [1, 2, 4, 8]:
            orders = [r[f"order{p}{rep}"] for r in allrows for rep in (0, 1)]
            n = np.mean([min(len(x), k) for x, y, t in orders])
            valid = np.mean([sum(y[:k]) for x, y, t in orders])
            setup = np.mean([t for x, y, t in orders])
            reuse.append(
                {
                    "policy": POL[p],
                    "k": k,
                    "area": area,
                    "hits": valid,
                    "anchors": np.mean([any(y[:k]) for x, y, t in orders]),
                    "distinct_per_anchor": n,
                    "exhausted": np.mean([len(x) < k for x, y, t in orders]),
                    "cached_ms": (wall + setup) / 1e6,
                    "cold_projection_ms": (wall + setup) * k / 1e6,
                    "rows": 697,
                    "cold_rows": k * 697,
                }
            )
    save("reuse", reuse)
    if phase == "confirm":
        tests = [infer(col) for col in vals.T]
        for t, h in zip(tests, holm([v["p"] for v in tests]), strict=True):
            t["holm"] = h
        save("primary", tests)
        win = [t["holm"] <= 0.05 and t["effect"] > 0 for t in tests]
        loss = [t["holm"] <= 0.05 and t["effect"] < 0 for t in tests]
        disposition = (
            "C"
            if any(loss[:2]) and all(t["effect"] <= 0 for t in tests[:2])
            else ("B" if any(win[:2]) else "Inconclusive")
        )
        (OUT / "decision").write_text(disposition)
        # Independent enumeration from independently verified block differences.
        for col, t in zip(np.array(verified).T, tests, strict=True):
            sums = np.array([0.0])
            for v in col:
                sums = (sums[:, None] + np.array([v, -v])).flatten()
            assert abs(np.mean(abs(sums) >= abs(col.sum()) - 1e-10) - t["p"]) <= 1e-12
            idx = np.random.default_rng(45019).integers(20, size=(50000, 20))
            assert (
                max(abs(np.array(interval(col[idx].mean(1))) - [t["lo"], t["hi"]]))
                < 1e-12
            )


if OUT.name.endswith("history"):
    history()
elif OUT.name.endswith("dev"):
    summarize("dev", 4)
else:
    summarize("confirm", 20)
