import matplotlib.pyplot as plt
import numpy as np

from reuse.core import OUT
from reuse.results import read, vec

a = read("study9")
fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
for i, name in enumerate(["early", "middle", "late", "periodic"]):
    x = vec(a, name + "_complete", "shift") - vec(a, name + "_aug", "shift")
    rng = np.random.default_rng(881)
    lo, hi = np.percentile(
        np.mean([rng.choice(z, (10000, 8)).mean(1) for z in x.reshape(4, 8)], 0),
        [2.5, 97.5],
    )
    print(name, x.mean(), lo, hi, x.reshape(4, 8).mean(1))
    for j, val in enumerate(x.reshape(4, 8).mean(1)):
        ax.scatter(
            i + (j - 1.5) * 0.09,
            val * 100,
            s=50,
            label=f"Rule {j + 1}" if i == 0 else None,
        )
    ax.plot([i - 0.2, i + 0.2], [x.mean() * 100] * 2, color="#1e3048", lw=2)
ax.axhline(0, ls="--", color="gray")
ax.set_xticks(range(4), ["Early", "Middle", "Late", "Periodic"])
ax.set_ylabel("Change in shifted error (pp)")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
fig.savefig(OUT / "timing.png", dpi=180)
