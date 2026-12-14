import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

from transfer.diagnostics import fixtures

pairs = [
    ("complete", "two"),
    ("interact", "literal"),
    ("rel", "relRandom"),
    ("legit", "interact"),
    ("hidden", "hiddenRandom"),
]
extra = [
    ("complete", "one"),
    ("complete", "random"),
    ("complete", "verified"),
    ("complete", "union"),
    ("complete2", "two2"),
    ("completeLocal", "twoLocal"),
    ("group", "random"),
    ("interact", "group"),
    ("margin", "marginRandom"),
    ("contrast", "contrastRandom"),
    ("region", "masks"),
    ("psdd", "empirical"),
    ("psdd", "smooth"),
    ("hidden", "interact"),
    ("rel", "interact"),
    ("combo", "rel"),
    ("combo", "legit"),
    ("defect", "interact"),
    ("joint", "legit"),
    ("targeted", "hidden"),
    ("direct", "joint"),
    ("interact", "random"),
]


def save(out, k, head, rows):
    with (out / (k + ".csv")).open("x") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(head.split())
        w.writerows(rows)


def load(d, k):
    return json.loads((d / (k + ".json")).read_text())


def summarize(root, out, contrasts, B, boot):
    out.mkdir()
    raw = []
    geom = []
    exposure = []
    metrics = "shift id reverse worst regression change sensitivity newSensitivity hiddenVar hiddenRatio"
    cols = "seconds unique point_bits orbit_bits train_change preserved legitimate fixed invalid train_acc"
    for d in sorted(root.iterdir()):
        seed, task, arch = map(int, d.name.split("-"))
        ev = load(d, "evidence")
        info = load(d, "changes")
        scores = load(d, "scores")
        f = ev["family"]
        sizes = np.array([len(s) for s, n in f])
        z = dict(np.load(d / "eval.npz"))
        inp = dict(np.load(d / "inputs.npz"))
        for arm, score in scores.items():
            line = [seed, task, arch, arm, *score]
            assert np.mean((z[arm] > 0) == z["labels"]) == score[0]
            if arm == "parent":
                raw.append(line + [np.nan] * 16)
                continue
            a = info[arm]
            cov = ev["coverage"].get(a["policy"], [np.nan] * 6)
            raw.append(line + [a[c] for c in cols.split()] + cov)
            assert a["orbit_bits"] == 0
        for arm, control in contrasts:
            if arm not in info or control not in info:
                continue
            lo, hi = sorted([arm, control])
            p, q = [inp.get(info[k]["policy"]) for k in (arm, control)]
            same = p is not None and q is not None and p.shape == q.shape
            diff = float(np.mean(p != q)) if same else np.nan
            geom.append(
                [
                    seed,
                    task,
                    arch,
                    arm,
                    control,
                    *info[lo][hi + "Grad"],
                    *info[lo][hi + "Update"],
                    diff,
                    np.mean((z[arm] > 0) != (z[control] > 0)),
                    100 * (scores[arm][0] - scores[control][0]),
                ]
            )
        for j, (s, n) in enumerate(f):
            x = inp["x"][j]
            start = x // 256 * 256
            y = inp["y"][start : start + 256]
            u = x % 256
            e = np.arange(256) ^ u
            alive = (e[:, None] & s) == 0
            overlap = int(alive.sum(1).max())
            mass = int(alive.sum() - alive.any(1).sum())
            avail = int((alive.any(1) & (y != y[u])).sum())
            row = [seed, task, arch, j, sizes[j], len(n), mass, overlap, avail]
            for suffix in ("", "2", "Local"):
                row.extend(
                    [
                        int((inp["complete" + suffix][j] != inp[k + suffix][j]).sum())
                        for k in ["two", "random"]
                    ]
                )
            exposure.append(row)
    save(
        out,
        "effects",
        "seed task arch arm " + metrics + " " + cols + " sr S nr N joint J",
        raw,
    )
    save(
        out,
        "geometry",
        "seed task arch arm control gradientCos gradientDist updateCos updateDist slotDiff decisionDiff pp",
        geom,
    )
    save(
        out,
        "exposure",
        "seed task arch j terms clauses duplicateMass maxOverlap crossLabelVolume two random two2 random2 twoLocal randomLocal",
        exposure,
    )
    save(out, "fixtures", "terms clauses budget counts", fixtures())
    arms = list(scores.keys())
    assert len(raw) == 8 * B * len(arms)
    mean = []
    for k in arms:
        for t in [-1, *range(4)]:
            for a in [-1, 0, 1]:
                r = np.array(
                    [
                        v[4:]
                        for v in raw
                        if v[3] == k and t in (-1, v[1]) and a in (-1, v[2])
                    ]
                )
                v = r.mean(0)
                totals = r.sum(0)
                ratios = [
                    totals[j] / totals[j + 1] if totals[j + 1] else np.nan
                    for j in [15, 17, 20, 22, 24]
                ]
                mean.append([k, t, a, *v, *ratios])
    save(
        out,
        "means",
        "arm task arch "
        + metrics
        + " "
        + cols
        + " sr S nr N joint J preserveRate fixRate srCov nrCov pairCov",
        mean,
    )
    idx = np.random.default_rng(boot).integers(B, size=(20000, B))
    contrasts_out = []
    for k, c in contrasts:
        batch = np.array([v[5:] for v in geom if v[3:5] == [k, c]], float)
        if len(batch) == 0:
            continue
        values = batch[:, -1].reshape(B, 8).mean(1)
        lo, hi = np.percentile(values[idx].mean(1), [2.5, 97.5])
        wins = int((values > 0).sum())
        losses = int((values < 0).sum())
        n = wins + losses
        p = min(
            1, 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
        )
        contrasts_out.append([k, c, *batch.mean(0), lo, hi, wins, losses, p, *values])
    save(
        out,
        "paired",
        "arm control gradientCos gradientDist updateCos updateDist slotDiff decisionDiff pp low high wins losses sign "
        + " ".join(f"b{j}" for j in range(B)),
        contrasts_out,
    )
    if B == 6:
        locked = max(contrasts_out[:5], key=lambda r: abs(r[8]))
        print("pilot selection", locked[:13])
        (out / "selection.json").write_text(json.dumps(locked[:2]))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]), pairs + extra, 6, 5220)
