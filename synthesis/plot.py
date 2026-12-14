import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

p = Path(__file__).parent
with (p / "methods.csv").open() as f:
    rows = list(csv.DictReader(f))


def paired(m):
    return np.array(
        [
            sum(
                float(r["medianUS"])
                for r in rows
                if int(r["seed"]) == s and r["mode"] == m
            )
            for s in range(10101, 10117)
        ]
    )


fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
for m, c, s in [("direct", "#006a68", "o"), ("point", "#bb491c", "s")]:
    ax.scatter(
        np.arange(1, 17),
        paired("complete") / paired(m),
        color=c,
        label=f"Complete / {m}",
        marker=s,
        s=48,
    )
ax.axhline(1, color="#23384d", ls="--")
ax.axvline(8.5, color="#ccc")
ax.set_yscale("log")
ax.set_xticks(range(1, 17))
ax.set_xlabel("Parent (seed minus 10100)         1–8 Switch      •      9–16 AND-OR")
ax.set_ylabel("Paired time ratio  ·  lower is better")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
fig.savefig(p / "performance.png", dpi=175)
