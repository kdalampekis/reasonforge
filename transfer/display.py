import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transfer.summary import save


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def conditional(name, short):
    p = Path("transfer") / name
    output = []
    cache = {}
    for x in table(p / "core.csv"):
        tag = "-".join(x[j] for j in ("seed", "task", "arch"))
        if tag not in cache:
            cache[tag] = dict(
                np.load(Path("artifacts/transfer") / short / tag / "eval.npz")
            )
        z = cache[tag]
        subset = z["ids"] % 16 == int(x["core"])
        scores = [
            100 * np.mean((z[a][subset] > 0) == z["labels"][subset])
            for a in ("complete", "two", "random", "verified", "oracle")
        ]
        assert abs(scores[0] - scores[1] - float(x["pp"])) < 1e-10
        output.append([*list(x.values()), *scores])
    save(
        p,
        "subgroups",
        "seed task arch core trainAnchorsOverTwo changedFraction pp complete two random verified oracle",
        output,
    )
    for n in range(5):
        rows = [np.array(x[5:], float) for x in output if int(x[4]) == n]
        avg = np.mean(rows, 0)
        print(name, n, len(rows), np.round([avg[0], avg[1], *(avg[2] - avg[3:])], 3))


def plot():
    fig, ax = plt.subplots(figsize=(8, 3.4))
    r = table(Path("transfer/independent/paired.csv"))[:4]
    for i, row in enumerate(r):
        y = 3 - i
        ax.scatter(
            [float(row["b" + str(j)]) for j in range(16)],
            np.full(16, y + 0.14),
            s=17,
            color="#6d90af",
            alpha=0.6,
        )
        ax.plot([float(row["low"]), float(row["high"])], [y, y], lw=3, color="#006655")
        ax.plot(float(row["pp"]), y, "D", color="#006655")
    ax.axvline(0, color="#263748", lw=1)
    ax.set_yticks(
        [3, 2, 1, 0],
        ["Examples alone", "Regrouped terms", "Semantic constraints", "Uniform oracle"],
    )
    ax.set_ylim(-0.32, 3.55)
    ax.set_xlabel("Preservation minus comparator, percentage points")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("transfer/effects.png", dpi=170)


if __name__ == "__main__":
    conditional("pilot", "p1")
    conditional("independent", "ind1")
    plot()
