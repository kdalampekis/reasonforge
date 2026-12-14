"""Post-audit descriptive plots and query accounting."""

import csv

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from iterative.audit import ARMS, OUT, save


def display():
    with (OUT / "means.csv").open() as f:
        data = list(csv.DictReader(f))
    fig, (ax, b) = plt.subplots(
        1, 2, figsize=(12, 5), width_ratios=[1.25, 1], layout="constrained"
    )
    costs = []
    palette = [
        "#00786a",
        "#263f76",
        "#c24431",
        "#8651ae",
        "#b47913",
        "#728190",
        "#599ec9",
    ]
    for arm, color in zip(ARMS, palette, strict=True):
        rows = [r for r in data if r["arm"] == arm]
        y = np.array([float(v["shift"]) for v in rows])
        ax.plot(
            range(6),
            y,
            marker="o",
            label=arm,
            color=color,
            lw=2,
            ms=4,
            ls="--" if arm in ("scratch", "shuffle") else "-",
        )
        if arm in ["fresh", "static", "reason", "shuffle"]:
            b.plot(
                range(1, 6),
                [float(v["devAgain"]) for v in rows[1:]],
                "o-",
                color=color,
                label=arm,
                lw=2,
            )
        for i in range(1, 6):
            costs.append(
                {
                    "arm": arm,
                    "round": i,
                    "gain": y[i] - y[i - 1],
                    "per1000SearchRows": (y[i] - y[i - 1]) / 1.024,
                    "per1000ForwardRowsIncludingUpdates": (y[i] - y[i - 1])
                    / (31 * 1.024),
                    "cumulativePer1000CachedLabels": (y[i] - y[0]) / 1.024,
                }
            )
    for p, title in [
        (ax, "Shift accuracy (%)"),
        (b, "Recurring errors per 1,024 inputs"),
    ]:
        p.set_title(title, loc="left", weight="bold")
        p.grid(axis="y", alpha=0.22)
        p.set_xlabel("Completed rounds")
        p.spines[["top", "right"]].set_visible(False)
        p.legend(
            frameon=False,
            ncol=2,
            fontsize=9,
            loc="upper left" if p == b else "lower right",
        )
    b.set_xticks(range(1, 6))
    fig.savefig(OUT / "trajectory.png", dpi=160)
    save("costs", costs)


if __name__ == "__main__":
    display()
