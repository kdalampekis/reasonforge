import matplotlib.pyplot as plt
import numpy as np

from emergence.analysis import read
from emergence.study import EPOCHS, OUT

s = read("metrics")
p = read("patches")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
for j in [1, 2]:
    r = p[(p.layer == j) & (p.discord == 1) & (p.mode == "union")]
    sizes = np.bitwise_count(r.mask)
    print(j, sizes.mean(), (sizes == 6).sum(), r.same.sum(), (r.witness >= 0).sum())
    u = p[(p.layer == j) & (p.discord == 1) & (p.mode == "largest")]
    print(
        "largest",
        u.same.sum(),
        (u.flip * u.same).sum(),
        (u.flip * (u.witness >= 0)).sum(),
    )
    z = p[(p.layer == j) & (p.discord == 1) & np.char.startswith(p.mode, "unit")]
    print("single", z.flip.sum(), (z.flip * (z.witness >= 0)).sum(), len(z))
    a = s[(s.domain == "reachable") & (s.layer == j)]
    c = a.collision.reshape(-1, 6)
    print("new loss 10 to 60", ((c[:, 3] == 0) & (c[:, 5] > 0)).sum())
    print("multi route", sum(a.states[a.t == 60] > 2))
    axes[1].plot(range(6), c.mean(0) * 100, "o-", label=f"Layer {j}")
a = s[(s.domain == "full") & (s.layer == 0)]
for col, label in [
    ("train", "Training accuracy"),
    ("risk", "Shifted error"),
    ("warning", "Nuisance flips"),
]:
    axes[0].plot(range(6), a[col].reshape(-1, 6).mean(0) * 100, "o-", label=label)
for ax, title in zip(
    axes, ["Decisions (%)", "Minimum error from collisions (%)"], strict=True
):
    ax.set_xticks(range(6), EPOCHS)
    ax.set_xlabel("Epoch")
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
fig.savefig(OUT / "trajectory.png", dpi=180)
