import matplotlib.pyplot as plt
import numpy as np

from conflicts.analysis import read

a = read("students")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained", sharey=True)
for ax, source, title in zip(
    axes, ["clean", "noise"], ["Clean labels", "One corrupted label"], strict=True
):
    for j, m in enumerate(["distance", "all"]):
        x = a.error[(a.source == source) & (a.method == m)].reshape(4, 10)
        ax.bar(
            np.arange(4) + j * 0.36 - 0.18,
            100 * x.mean(1),
            0.35,
            color=["#24507b", "#078373"][j],
            label=["Distance", "All MUS"][j],
        )
    ax.set_xticks(range(4), ["Term", "Interaction", "XOR", "Sensor"])
    ax.set_title(title)
    ax.spines[["right", "top"]].set_visible(False)
axes[0].set_ylabel("Student held-out error (%)")
axes[0].legend(frameon=False)
fig.savefig("conflicts/transfer.png", dpi=180)
