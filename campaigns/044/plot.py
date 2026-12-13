"""Plot the empirical set lattice and budget simulation from saved records."""

import matplotlib

matplotlib.use("Agg")
from core import O, load
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D


def main():
    c = next(t for t in load("formal") if t["id"] == 150)
    curves = load("curves")
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    pos = {}
    for n in range(5):
        row = [j for j in range(16) if j.bit_count() == n]
        for i, j in enumerate(row):
            pos[j] = (i - (len(row) - 1) / 2, n)
    for j, (x, y) in pos.items():
        for k in range(4):
            if j & (1 << k):
                u, v = pos[j ^ (1 << k)]
                a.plot([x, u], [y, v], color="#dce1e5", lw=1, zorder=-1)
        color = (
            "#a63657"
            if j in c["hits"]
            else "#697989"
            if j in c["abstain"]
            else "#006b64"
        )
        a.scatter(x, y, s=600, color=color)
        a.text(x, y, str(j), color="white", weight="bold", ha="center", va="center")
    a.set(
        xticks=[],
        yticks=range(5),
        ylabel="Number of margins added",
        ylim=(-0.6, 4.55),
        xlim=(-3, 3),
    )
    a.set_title("A   Receipt 150 · Tesseract", loc="left", weight="bold")
    a.legend(
        handles=[
            Line2D([], [], color=v, marker="o", ls="", label=k)
            for k, v in zip(
                ["Correct", "Wrong", "Absent"],
                ["#006b64", "#a63657", "#697989"],
                strict=True,
            )
        ],
        frameon=False,
        ncols=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
    )
    for engine, style in [("tess", "-"), ("vision", "--")]:
        for policy, color in [("cardinality", "#006b64"), ("uniform", "#a63657")]:
            budgets = [1, 4, 8, 15]
            b.plot(
                budgets,
                [curves[f"{engine}/{policy}/{q}"]["sources"] for q in budgets],
                marker="o",
                color=color,
                ls=style,
                label=f"{engine} · {policy}",
            )
    b.set(
        xticks=budgets,
        yticks=range(7),
        xlabel="Nonidentity queries per eligible page",
        ylabel="Pages with a replayed wrong value",
        ylim=(-0.2, 6.35),
    )
    b.set_title("B   Simulated search prefixes", loc="left", weight="bold")
    b.grid(axis="y", alpha=0.2)
    b.legend(frameon=False, ncol=2, fontsize=8, loc="lower right")
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.savefig(O / "discovery.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
