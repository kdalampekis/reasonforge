import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __name__ == "__main__":
    root = Path("results/depth")
    with (root / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))

    def value(task, method, metric):
        return float(
            next(
                r["mean"]
                for r in rows
                if r["task"] == task and r["method"] == method and r["metric"] == metric
            )
        )

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for j, (arch, label, color) in enumerate(
        [("original", "Original", "#126e76"), ("deep", "Deeper", "#b05019")]
    ):
        methods = ["minimal", "matched", "shortest", "flip", "l0_3", "gradient_3"]
        count = [round(5 * value("discoveries_" + arch, m, "hit")) for m in methods]
        bars = ax.barh(
            np.arange(6) + 0.35 * j, count, height=0.32, color=color, label=label
        )
        ax.bar_label(bars, padding=3)
        repairs = [
            "continued_mean",
            "minimal_mean",
            "alternatives_mean",
            "alternatives_max",
            "alternatives_preserve",
        ]
        shift = [100 * value("repairs_" + arch, m, "shift") for m in repairs]
        bx.plot(np.arange(5), shift, "o-", color=color, label=label)
        for i, v in enumerate(shift):
            bx.text(i, v + 1.4, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_yticks(
        np.arange(6) + 0.175,
        [
            "Minimal",
            "Size matched",
            "Shortest",
            "Random flip",
            "Margin ≤3",
            "Gradient ≤3",
        ],
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 19)
    ax.legend(loc="lower right", frameon=False)
    ax.set_xlabel("Same-source failures per 80 proposals")
    bx.set_xticks(
        range(5), ["Continue", "Minimal", "Pool\nmean", "Pool\nmax", "Pool +\npreserve"]
    )
    bx.set_ylim(38, 80)
    bx.set_ylabel("Reversed-shift accuracy (%)")
    bx.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_title("A   Discovery with one attempt per source", loc="left", weight="bold")
    bx.set_title("B   Repair after validation", loc="left", weight="bold")
    for a in [ax, bx]:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / "outcomes.png", dpi=170)
