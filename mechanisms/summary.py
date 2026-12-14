import matplotlib.pyplot as plt
import numpy as np

from mechanisms.analysis import read
from mechanisms.design import COUNTS, OUT

a = read("scores")
b = read("timing_scores")
g = np.random.default_rng(1171)


def vector(data, arm, key="strong"):
    return (
        np.sort(data[data["arm"] == arm], order=["seed", "budget"])[key]
        .reshape(-1, 10, 2)
        .mean(2)
    )


def summary(x):
    sample = np.mean([g.choice(z, (10000, 10)).mean(1) for z in x], axis=0)
    return np.round(np.r_[x.mean(), np.percentile(sample, [2.5, 97.5])] * 100, 3)


print("timing results and differences vs augmentation")
for name in ["early", "middle", "late", "periodic"]:
    base = vector(b, "aug_" + name)
    for arm in ["aug", "inv", "combined"]:
        val = vector(b, arm + "_" + name)
        print(name, arm, round(val.mean() * 100, 3), summary(val - base))
for k in ["worst", "covered", "macro", "falseRate", "flips", "strong"]:
    print(k, summary((vector(a, "complete", k) - vector(a, "combined", k))[2:]))
print("seconds", b["seconds"].sum(), read("timing_tasks")["build"].sum())
print("prime totals", [(z["positive"].sum(), z["negative"].sum()) for z in [a, b]])
print(
    "tasks overlap",
    [
        (i, np.mean(read("tasks")["overlap"][read("tasks")["count"] == i]))
        for i in COUNTS
    ],
)
print("regions", len(read("regions")), len(read("timing_regions")))
fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
for ax, k, title in zip(
    axes,
    ["strong", "worst"],
    ["Shifted error · lower is better", "Worst exclusive accuracy · higher is better"],
    strict=True,
):
    for m, color, mark in [
        ("aug", "#b85c2b", "o"),
        ("combined", "#174776", "s"),
        ("complete", "#009375", "^"),
    ]:
        ax.plot(
            range(5),
            vector(a, m, k).mean(1) * 100,
            marker=mark,
            label={
                "aug": "Augmentation",
                "combined": "Separation + invariance",
                "complete": "Complete",
            }[m],
            color=color,
        )
    ax.set_xticks(range(5), COUNTS)
    ax.set_xlabel("Positive prime implicants")
    ax.set_title(title, fontsize=11)
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_ylabel("Percent")
axes[0].legend(frameon=False, fontsize=8)
fig.savefig(OUT / "complexity.png", dpi=180)
