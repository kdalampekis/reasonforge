import csv
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import iteration_audit
import matplotlib.pyplot as plt
import numpy as np
from mechanism import ARCHS, SEEDS
from mechanism_audit import OUT, inference


def read_table(name):
    with (OUT / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def conditional():
    summary = []
    for arch in ARCHS:
        cases = [r for r in read_table("severity") if r["arch"] == arch]
        for label, predicate in [
            ("all", lambda r: True),
            (
                "equal_codes_reversed",
                lambda r: r["minimal_reversed"] == r["other_reversed"],
            ),
            (
                "higher_nonminimal",
                lambda r: float(r["other_severity"]) > float(r["minimal_severity"]),
            ),
            (
                "otherwise",
                lambda r: float(r["other_severity"]) <= float(r["minimal_severity"]),
            ),
        ]:
            rows = [r for r in cases if predicate(r)]
            values = {
                k: np.array(
                    [
                        mean(float(r[k]) for r in rows if r["seed"] == s)
                        for s in sorted({r["seed"] for r in rows})
                    ]
                )
                for k in (
                    "minimal_severity",
                    "other_severity",
                    "minimal_shift",
                    "other_shift",
                )
            }
            summary.append(
                {
                    "arch": arch,
                    "subset": label,
                    "pairs": len(rows),
                    **{k: v.mean() for k, v in values.items()},
                    **inference(values["other_shift"] - values["minimal_shift"]),
                }
            )
    iteration_audit.OUT = OUT
    iteration_audit.save("isolated", summary)


def plot():
    rows = read_table("branches")
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, (left, right, title, labels) in zip(
        axes,
        [
            (
                "nonminimal_mean",
                "minimal_mean",
                "A   Validated sets",
                ["Nonminimal", "Minimal"],
            ),
            (
                "continued_mean",
                "pool_mean",
                "B   Pooled errors",
                ["Continue", "Replay"],
            ),
            (
                "pool_mean",
                "pool_preserve",
                "C   Preservation",
                ["Replay", "Replay + MSE"],
            ),
        ],
    ):
        for arch, col, offset in [
            ("original", "#116a70", -0.025),
            ("deep", "#b65717", 0.025),
        ]:
            v = np.array(
                [
                    [
                        100 * float(r["shift"])
                        for r in rows
                        if r["arch"] == arch and r["method"] == m
                    ]
                    for m in [left, right]
                ]
            )
            assert v.shape == (2, len(SEEDS))
            pos = np.arange(2) + offset
            ax.plot(pos, v, color=col, lw=0.7, alpha=0.22)
            ax.plot(pos, v.mean(1), "o-", label=arch.capitalize(), color=col, lw=2)
            for i, t in enumerate(v.mean(1)):
                ax.text(
                    pos[i], t + 2, f"{t:.1f}", color=col, ha="center", weight="bold"
                )
        ax.set_xticks([0, 1], labels)
        ax.set_xlim(-0.24, 1.24)
        ax.set_ylim(25, 100)
        ax.set_title(title, loc="left", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Reversed-shift accuracy (%)")
    axes[1].legend(loc="lower right", ncol=2, frameon=False)
    fig.savefig(OUT / "paired.png", dpi=180)


if __name__ == "__main__":
    conditional()
    plot()
