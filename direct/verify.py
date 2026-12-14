"""Independent ternary enumeration and post hoc paired sensitivity."""

from itertools import product

import matplotlib.pyplot as plt
import numpy as np

from controller.analysis import read
from direct.engine import OUT, ROOT, I
from direct.score import manifest


def sensitivity(x):
    x = x[x != 0]
    signs = np.array(list(product([-1, 1], repeat=len(x))))
    return len(x), sum(abs(signs @ x) >= abs(x.sum())), len(signs)


def main():
    manifest(False)
    cubes = [(m, int(v)) for m in range(64) for v in I[I & m == I]]
    pos = {z: i for i, z in enumerate(cubes)}
    masks = np.stack([(I & m) == v for m, v in cubes])
    parent = np.array(
        [
            [
                pos[m & ~(1 << j), v & ~(1 << j)] if m >> j & 1 else len(cubes)
                for j in range(6)
            ]
            for m, v in cubes
        ]
    )
    files = sorted(ROOT.glob("*/*-*-*.npz"))
    assert len(files) == 2688
    for path in files:
        with np.load(path) as a:
            p = a["pred"]
            mono = np.r_[~((masks & p).any(1) & (masks & ~p).any(1)), False]
            idx = np.where(mono[:-1] & ~mono[parent].any(1))[0]
            assert {(m, v, int(p[v])) for m, v in (cubes[i] for i in idx)} == set(
                map(tuple, a["after"])
            )
    print("prime sets verified", len(files))
    a = read("matched")
    z = a[(a.source == "clean") & (a.condition == "sharedSensor")]
    print("E1", sensitivity(z.error[z.mode == "all"] - z.error[z.mode == "distance"]))
    data = np.genfromtxt(
        OUT / "states.csv", names=True, dtype=None, encoding="utf8", delimiter=","
    ).view(np.recarray)
    f = data[(data.regime == "fixed") & (data.t == 4)]
    for x, y in [
        ("fresh", "shuffled"),
        ("fresh", "semantic"),
        ("formal", "constrained"),
    ]:
        diff = f.error[f.arm == x] - f.error[f.arm == y]
        print(x, y, sensitivity(diff), diff.reshape(3, 8).mean(1))
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained", sharey=True)
    for ax, regime, title in zip(
        axes, ["fixed", "active"], ["Same examples", "Same label budget"], strict=True
    ):
        for arm, name in [
            ("ordinary", "Ordinary"),
            ("shuffled", "Shuffled"),
            ("semantic", "Rules"),
            ("fresh", "Fresh"),
            ("formal", "Formal selection"),
        ]:
            z = data[(data.arm == arm) & (data.regime == regime)]
            ax.plot(
                [12, 15, 18, 21, 24],
                100 * np.r_[z.parent.mean(), z.error.reshape(-1, 4).mean(0)],
                ".-",
                label=name,
            )
        ax.set_title(title)
        ax.set_xticks([12, 15, 18, 21, 24])
        ax.set_xlabel("Labels")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Held-out error (%)")
    fig.legend(loc="outside lower center", ncol=5, frameon=False)
    fig.savefig(OUT / "curve.png", dpi=180)


if __name__ == "__main__":
    main()
