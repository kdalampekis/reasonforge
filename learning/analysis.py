"""Read archived outputs only, paired summaries and information exposure."""

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir()
names = [
    "ood",
    "id",
    "worst",
    "regression",
    "recovered",
    "sensitive",
    "missed",
    "confident_error",
    "invariant_sr",
    "lost_sr",
    "new_sensitivity",
]
data: dict = {}
raw = []
for d in sorted(base.iterdir()):
    seed, t = map(int, d.name.split("-"))
    rows = json.loads((d / "metrics.json").read_text())
    logs, times = json.loads((d / "fit.json").read_text())
    with np.load(d / "train.npz") as a:
        for arm, vals in rows.items():
            extra = [np.nan] * 9
            if arm in a.files:
                q = a[arm]
                fam = json.loads((d / "parent.json").read_text())
                choices = [
                    s[:1]
                    if arm == "one"
                    else s[:2]
                    if arm == "two"
                    else [int(np.bitwise_or.reduce(s))]
                    if arm == "union"
                    else s
                    for s, n in fam
                ]
                satisfied = np.array(
                    [any(mask & r == 0 for r in choices[j]) for j, mask in q[:, [2, 4]]]
                )
                extra = [
                    q[:, 5].mean(),
                    q[::2, 5].mean(),
                    q[1::2, 5].mean(),
                    q[:, 8].mean(),
                    np.mean(q[:, 0] != a["complete"][:, 0]),
                    len(set(q[:, 0])),
                    np.mean(q[:, 6] > q[:, 7]),
                    np.mean(satisfied == q[:, 9]),
                    np.mean(q[:, 7] != q[:, 9]),
                ]
            f = json.loads((d / f"{arm}.json").read_text())
            stats = [np.mean([len(s) >= k for s, n in f]) for k in (2, 3)]
            stats.append(np.mean([any(not (r & 15) for r in s) for s, n in f]))
            stats.extend(
                [
                    np.mean(
                        [
                            any(not (r & 15) for r in s)
                            and any(not (r & 240) for r in s)
                            for s, n in f
                        ]
                    )
                ]
            )
            metrics = [*vals, *stats, *extra, logs[arm][-1], *times[arm]]
            raw.append([seed, t, arm, *metrics])
            data.setdefault(arm, np.empty((8, 4, len(metrics))))[seed - 4701, t] = (
                metrics
            )
cols = names + [
    "multi",
    "three",
    "pure_nuisance",
    "both",
    "hard",
    "same_error",
    "changed_error",
    "exact_nr",
    "diff_complete",
    "distinct",
    "outside_no_flip",
    "preference_miss",
    "actual_miss",
    "final_loss",
    "fit_s",
    "save_extract_s",
    "policy_s",
]


def save(name, head, rr):
    with (out / f"{name}.csv").open("x") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(head)
        w.writerows(rr)


save("raw", ["seed", "task", "arm", *cols], raw)
save(
    "means",
    ["task", "arm", *cols],
    [[j, k, *a[:, j].mean(0)] for k, a in data.items() for j in range(4)]
    + [["all", k, *a.mean((0, 1))] for k, a in data.items()],
)
samples = np.random.default_rng(4720).integers(8, size=(20000, 8))
rows = []
points = []
for name, arm, ctrl, tasks in [
    ("E01", "one", "random", [0]),
    ("E02", "necessary", "verified", range(4)),
    ("E03", "complete", "union", range(1, 4)),
    ("E04", "complete", "mixed", range(1, 4)),
]:
    v = data[arm][:, tasks].mean(1)
    for key, a in data.items():
        delta = 100 * (v[:, 0] - a[:, tasks, 0].mean(1))
        ci = np.percentile(delta[samples].mean(1), [2.5, 97.5])
        wins = sum(delta > 0)
        losses = sum(delta < 0)
        n = int(wins + losses)
        p = min(
            1.0, 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n
        )
        diff = 100 * (v[:, 1] - data["parent"][:, tasks, 1].mean(1)).mean()
        row = [name, arm, key, delta.mean(), *ci, wins, losses, p, diff, *delta]
        rows.append(row)
        if key == ctrl:
            points.append(row)
save(
    "comparisons",
    [
        "study",
        "arm",
        "against",
        "pp",
        "lo",
        "hi",
        "wins",
        "losses",
        "sign",
        "id_vs_parent",
    ]
    + list(range(4701, 4709)),
    rows,
)
prev = 0.0
for j, row in enumerate(sorted(points, key=lambda x: x[8])):
    prev = min(1.0, max(prev, row[8] * (4 - j)))
    row.extend([prev, bool(row[3] >= 2 and row[4] > 0 and row[9] >= -2)])
save(
    "primary",
    [
        "study",
        "arm",
        "against",
        "pp",
        "lo",
        "hi",
        "wins",
        "losses",
        "sign",
        "id_vs_parent",
    ]
    + list(range(4701, 4709))
    + ["holm", "screen"],
    points,
)
fig, ax = plt.subplots(figsize=(8, 4))
for j, row in enumerate(points):
    y = 3 - j
    ax.plot(row[10:18], np.full(8, y + 0.13), "o", ms=4, color="#8194ac", alpha=0.6)
    ax.plot(row[4:6], [y, y], lw=3, color="#115c61")
    ax.plot(row[3], y, "D", color="#115c61")
ax.axvline(0, color="#334155", lw=1)
ax.axvline(2, color="#b65531", ls="--", label="2 pp screen")
ax.set_yticks(range(3, -1, -1), [f"{a}  {b} − {c}" for a, b, c, *_ in points])
ax.set_ylim(-0.45, 3.65)
ax.set_xlabel("Shifted accuracy difference (percentage points)")
ax.set_title("Eight paired blocks per comparison", loc="left")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(out / "effects.png", dpi=170)
