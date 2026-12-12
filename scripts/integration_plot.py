import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path("results/integration")
    with (root / "runs.csv").open() as f:
        rows = list(csv.DictReader(f))

    def get(task, methods, metric):
        return np.array(
            [
                [
                    float(r[metric])
                    for r in rows
                    if r["task"] == task and r["method"] == method
                ]
                for method in methods
            ]
        )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
    a = axes[0]
    x = np.arange(5)
    for j, (style, color) in enumerate(
        [("Blind", "#d28b28"), ("Feasibility filter", "#136e75")]
    ):
        v = get(
            "factor",
            [
                s[:3] + str(j) + s[4:]
                for s in ("000000", "010000", "001000", "100000", "111011")
            ],
            "hits",
        ).sum(1)
        a.bar(x + j * 0.37 - 0.185, v, 0.35, color=color, label=style)
    a.set_xticks(x, ["Random", "Occlusion", "Margin", "Formal", "Combined"])
    a.set_ylim(0, 66)
    a.set_ylabel("Validated failures / 80 attempts")
    a.axhline(55, color="#505460", ls=":", lw=1)
    a.set_title("A    Hidden majority shift", loc="left", weight="bold")
    a.legend(frameon=False, loc="upper left")
    b = axes[1]
    methods = ["frequency", "class", "oracle"]
    for label, key, color in [
        ("Overall", "accuracy", "#485e92"),
        ("Worst group", "worst", "#136e75"),
    ]:
        v = get("balance_waterbirds", methods, key) * 100
        b.plot(np.arange(3), v, alpha=0.22, color=color, lw=1)
        b.plot(np.arange(3), v.mean(1), "o-", color=color, lw=2.5, label=label)
    b.set_xticks(range(3), ["Frequency", "Class balance", "Group oracle"])
    b.set_ylabel("Waterbirds development accuracy (%)")
    b.set_ylim(0, 103)
    b.set_title("B    Cost of balancing backgrounds", loc="left", weight="bold")
    b.legend(frameon=False, loc="center left")
    fig.savefig(root / "tradeoffs.png", dpi=155)


if __name__ == "__main__":
    main()
