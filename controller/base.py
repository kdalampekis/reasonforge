import csv
from pathlib import Path

import numpy as np
import torch

from conflicts.route import NAMES, G, H, fresh, targets
from openworld.world import X, fit, net

OUT = Path("controller")
ROOT = Path("artifacts/matched")
UNION = np.unique(np.vstack(G), axis=0)


def save(name, rows):
    with (OUT / (name + ".csv")).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pred(m, x=X):
    return m(x).detach().flatten().numpy() > 0


def teach(g, u, y, pool, p):
    cost = (g[:, u] != y).sum(1)
    return g[np.lexsort(((g[:, pool] != p[pool]).sum(1), cost))[0]]


def student(seed, x, teacher, pool, path):
    m = net(seed + 1000)
    fit(m, x, dict(zip(pool, teacher[pool].astype(int), strict=True)), 80)
    torch.save(m.state_dict(), path)
    return pred(m, x)


def changes(z, p, y, test):
    good = p[test] == y[test]
    bad = z[test] != y[test]
    return {
        "error": bad.mean(),
        "lost": int((good & bad).sum()),
        "fixed": int((~good & ~bad).sum()),
        "prior": 1 - good.mean(),
    }


def tasks():
    old = {r.tobytes() for r in H}
    old.update(r.astype(bool).tobytes() for _, _, r, _, _ in targets())
    old.update(r.astype(bool).tobytes() for _, _, r in fresh())
    for j, g in enumerate(G):
        opts = [r for r in g if r.tobytes() not in old]
        for k, i in enumerate(
            np.random.default_rng(170 + j).choice(len(opts), 6, replace=False)
        ):
            seed = 17001 + j * 6 + k
            truth = opts[i].astype(int)
            old.add(opts[i].tobytes())
            rng = np.random.default_rng(seed)
            order = rng.permutation(64)
            yield seed, NAMES[j], truth, order[:48], order[48:], int(rng.integers(16))
