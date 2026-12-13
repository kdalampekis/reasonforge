"""Display every sampled interaction in percentage points."""

import matplotlib
import numpy as np
from interaction_stats import rows

matplotlib.use("Agg")
from interaction_plan import OUT
from matplotlib import pyplot as plt


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True, layout="constrained")
    data = rows("diamonds")
    for ax, context, title in zip(
        axes, ("early", "late"), ("Empty context", "Six-example context"), strict=True
    ):
        ax.axvspan(-0.5, 0.5, color="#e7edf1")
        ax.axvline(0, lw=0.8, color="#718197")
        for arch, offset, color, marker in [
            ("original", 0.14, "#006660", "o"),
            ("deep", -0.14, "#933054", "D"),
        ]:
            group = [r for r in data if r["context"] == context and r["arch"] == arch]
            for r in group:
                y = 213 - int(r["seed"]) + offset
                v = float(r["I"])
                ax.plot([0, v], [y, y], lw=1.5, color=color)
                ax.scatter(
                    v,
                    y,
                    marker=marker,
                    s=32,
                    color=color,
                    label=arch.capitalize() if r["seed"] == "201" else None,
                )
                if context == "late" and abs(v) > 0.5:
                    ax.text(
                        v - 0.13,
                        y,
                        f"{v:.2f}",
                        ha="right",
                        va="center",
                        fontsize=9,
                        color=color,
                    )
        ax.set(
            xlim=(-2.8, 4.5),
            xticks=np.arange(-2, 5),
            yticks=np.arange(1, 13),
            yticklabels=np.arange(212, 200, -1),
        )
        ax.set_title(title, loc="left", weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="y", alpha=0.15)
    axes[0].set_ylabel("Development seed")
    axes[1].legend(frameon=False, loc="upper right")
    fig.supxlabel(
        "Interaction in accuracy points   ·   Shading marks −0.5 to +0.5", fontsize=11
    )
    fig.savefig(OUT / "interactions.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
