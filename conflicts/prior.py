import csv
from pathlib import Path

import numpy as np

from openworld.analysis import read
from openworld.world import targets


def save(name, data):
    with (Path("conflicts") / (name + ".csv")).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def main():
    a = read("history")
    det = read("detection")
    y = np.stack([v for _, _, v, _, _ in targets()])
    _, group = np.unique(y, axis=0, return_inverse=True)
    rng = np.random.default_rng(16000)
    ledger = []

    def ci(name, v, ids):
        avg = np.array([v[ids == j].mean() for j in np.unique(ids)])
        lo, hi = np.percentile(rng.choice(avg, (10000, len(avg))).mean(1), [2.5, 97.5])
        ledger.append(
            {"name": name, "clusters": len(avg), "mean": avg.mean(), "lo": lo, "hi": hi}
        )

    def loss(p, clip=0.0):
        l = np.where(a.label == 1, p, 1 - p)
        return -np.log2(np.maximum(l, clip))

    print("zero", sum(np.where(a.label == 1, a.closed, 1 - a.closed) == 0))
    for alpha in [0, 0.01, 0.05, 0.10, 0.20, 0.40, 1.0]:
        p = (1 - alpha) * a.closed + 0.5 * alpha
        z = loss(p, 1e-9)
        print(alpha, z.mean(), ((p - a.label) ** 2).mean())
        ci(f"open-smooth{alpha}", loss(a.open) - z, group[a.seed - 15001])
    print("open", loss(a.open).mean(), ((a.open - a.label) ** 2).mean())
    for m in ["entropy", "agnostic", "open", "margin"]:
        diff = det.rejected[det.arm == "hybrid"] - det.rejected[det.arm == m]
        ci("hybrid-" + m, diff[20:], group[20:])
    e = read("evaluation")
    for m in ["direct", "hybrid", "distill"]:
        diff = e.error[e.method == m] - e.error[e.method == "full"]
        ci(m + "-full", diff[20:], group[20:])
    save("audit", ledger)


if __name__ == "__main__":
    main()
