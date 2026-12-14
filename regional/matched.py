"""Post hoc controls. Match unique error count exactly on each parent."""

import json

import numpy as np
import torch

from regional.audit import write
from regional.train import ROOT, SEEDS, bits, extract, net, problem, replay, update


def fit(seed, d):
    q, x, y, _ = problem(seed)
    X = bits(q, 17)
    m = net(17, 0)
    src = ROOT / str(seed)
    logs = json.loads((src / "log.json").read_text())
    parent = torch.load(src / "parent.pt", weights_only=True)
    m.load_state_dict(parent)
    errors = np.random.default_rng([seed, 9451]).permutation(
        np.flatnonzero((replay(m, X)[0] > 0) != y)
    )
    d.mkdir()
    for k, n, r, steps in [
        ("flat", len(logs["flat1"]["rows"]), 10, 12),
        ("boundary", len(logs["boundary"]["rows"]), 1, 30),
    ]:
        m.load_state_dict(parent)
        c = errors[:n]
        assert len(c) == n and n
        hist = []
        for i in range(r):
            hist.append(
                update(m, X, torch.tensor(y, dtype=torch.double), x, c, steps, 0.003)
            )
            extract(x, replay(m, X)[0])
            torch.save(m.state_dict(), d / f"{k}{i}.pt")
        np.savez(d / f"{k}.npz", c=c, loss=hist)


def score(seed, d):
    src = ROOT / str(seed)
    q, _x, y, _ = problem(seed)
    model = net(17, 0)
    a = np.load(src / "audit.npz")
    z = np.load(src / "domain.npz")
    good = (a["train_parent"] > 0) == y
    protected = good & z["complete_masks"].any(0)
    rows = []
    for k in ["flat", "boundary"]:
        prev = seen = (a["parent"] > 0) != a["truth"]
        for i in range(10 if k == "flat" else 1):
            model.load_state_dict(torch.load(d / f"{k}{i}.pt", weights_only=True))
            bad = (replay(model, bits(a["ids"], 17))[0] > 0) != a["truth"]
            wrong = (replay(model, bits(q, 17))[0] > 0) != y
            ref = k + str(i + 1) if k == "flat" else k
            target = 100 * ((a[ref] > 0) == a["truth"]).mean()
            rows.append(
                {
                    "seed": seed,
                    "arm": k,
                    "r": i + 1,
                    "matched": 100 * (~bad).mean(),
                    "formal": target,
                    "again": (seen & ~prev & bad).sum(),
                    "lost": (wrong & protected).sum(),
                    "n": len(np.load(d / f"{k}.npz")["c"]),
                }
            )
            prev, seen = bad, seen | bad
    return rows


if __name__ == "__main__":
    out = ROOT.parent / "lr04_matched"
    out.mkdir()
    for seed in SEEDS:
        fit(seed, out / str(seed))
    write("matched", [row for seed in SEEDS for row in score(seed, out / str(seed))])
