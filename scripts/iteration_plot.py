import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    out = Path("results/iteration")
    with (out / "waterbirds.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for key, label, offset in [
        ("parent", "Parent", (-46, -6)),
        ("class", "Class balance", (6, -3)),
        ("outer_mean", "Periphery mean", (6, 6)),
        ("risk", "Conditional risk", (-90, -10)),
        ("outer_max", "Periphery max", (6, 8)),
        ("parent_max", "Error max", (-67, 6)),
        ("oracle", "Group oracle", (6, -3)),
    ]:
        a = (
            np.array(
                [
                    [float(r["accuracy"]), float(r["worst"])]
                    for r in rows
                    if r["method"] == key
                ]
            )
            * 100
        )
        x, y = a.mean(0)
        color = "#b35919" if key == "oracle" else "#156b71"
        ax.scatter(x, y, color=color, zorder=3)
        ax.annotate(
            label, (x, y), xytext=offset, textcoords="offset points", fontsize=9
        )
    ax.set(
        xlim=(75, 94),
        ylim=(5, 55),
        xlabel="Overall accuracy (%)",
        ylabel="Mean worst-group accuracy (%)",
    )
    ax.set_title("A   Waterbirds repair tradeoffs", loc="left", weight="bold")
    with (out / "agents.csv").open() as f:
        log = list(csv.DictReader(f))
    for p, name, color in [
        ("heuristic", "Heuristic", "#156b71"),
        ("single", "Qwen 3B", "#b35919"),
        ("random", "Random", "#65768d"),
    ]:
        vals = [
            sum(int(r["hits"]) for r in log if r["method"] == p and r["condition"] == c)
            for c in ["plain", "shuffle", "synonym", "lean", "distractor"]
        ]
        bx.plot(range(5), vals, "o-", label=name, color=color)
    bx.set_xticks(range(5), ["Original", "Shuffle", "Reword", "Trim", "Distractor"])
    bx.set(ylabel="Validated failures per 80 attempts", ylim=(0, 67))
    bx.set_title("B   Cumulative prompt changes", loc="left", weight="bold")
    bx.legend(
        frameon=False,
        ncol=3,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
    )
    for v in (ax, bx):
        v.spines[["top", "right"]].set_visible(False)
        v.grid(axis="y", alpha=0.2)
    fig.savefig(out / "outcomes.png", dpi=170)


if __name__ == "__main__":
    main()
