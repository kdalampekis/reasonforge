"""Finite Pareto envelopes, one staircase per seed. No interpolation of attainable operating points."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from internal.domain import OUT, write
from internal.stats import read


def draw():
    points = read("frontiers")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained", sharey=True)
    for ax, start, label, color in zip(
        axes, [10101, 10109], ["Switch", "AND–OR"], ["#155c88", "#00766a"], strict=True
    ):
        for seed in range(start, start + 8):
            values = [
                (float(r["damage"]), float(r["correction"]))
                for r in points
                if r["family"] == "ablation" and int(r["seed"]) == seed
            ]
            x, y = zip(*values, strict=True)
            ax.step(
                [*x, 100], [*y, y[-1]], where="post", color=color, lw=1.4, alpha=0.64
            )
        ax.set_title(label, loc="left", weight="bold", color=color)
        ax.set_xlabel("Allowed damage to initially correct decisions (%)")
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 40)
    axes[0].set_ylabel("Maximum original errors corrected (%)")
    fig.savefig(OUT / "frontier.png", dpi=170)
    rows = []
    for task in ["mnist", "pets", "waterbirds"]:
        for arm in ["parent", "target", "random", "ordinary", "full"]:
            cells = [r for r in read("images") if r["task"] == task and r["arm"] == arm]
            cols = ["natural", "domain", "robust", "repairWitnesses", "devWitnesses"]
            rows.append(
                {
                    "task": task,
                    "arm": arm,
                    **{k: np.mean([float(v[k]) for v in cells]) for k in cols},
                }
            )
    if not (OUT / "image_means.csv").exists():
        write("image_means", rows)


if __name__ == "__main__":
    draw()
