"""Post hoc student attribution. Read-only access to earlier fits."""

import sys
import time

import numpy as np
import torch

from iterative.audit import save
from iterative.extension import (
    bits,
    evidence,
    inputs,
    matrix,
    net,
    penalty,
    regroup,
    replay,
    restore,
    root,
    seeds,
)


def fit(panel, seed, a, d):
    src = root(panel) / f"{seed}-{a}"
    d.mkdir()
    q, x, y = inputs(seed)
    X = bits(q, 16 + (panel == "new"))
    Y = torch.tensor(y, dtype=torch.double)
    m = net(X.shape[1], a)
    restore(m, src, "parent")
    z, _ = replay(m, X)
    _, g = evidence(x, y, z)
    B = matrix(g)
    S = matrix(regroup(g, y, seed))
    j = np.unique(np.concatenate(g)) if g else np.array([], dtype=int)
    u = np.random.default_rng(seed).permutation(len(y))[: len(j)]
    teacher = torch.tensor(z[j]).sigmoid()
    hist: dict = {}
    for arm in [
        "shuffle",
        "hybridShuffle",
        "support",
        "mixture",
        "uniform",
        "oracle",
        "repeat",
    ]:
        restore(m, src, "init")
        opt = torch.optim.Adam(m.parameters(), lr=0.01)
        losses = []
        for _ in range(120):
            opt.zero_grad()
            v = m(X).flatten()
            b = torch.nn.functional.binary_cross_entropy_with_logits(
                v, Y, reduction="none"
            )
            loss = b[x].mean()
            if arm == "oracle":
                loss = loss + 0.2 * b.mean()
            elif len(j):
                if arm in ("support", "uniform"):
                    loss = loss + 0.2 * b[j if arm == "support" else u].mean()
                elif arm == "mixture":
                    loss = loss + 0.2 * penalty("mean", B, v, Y, b)
                else:
                    loss = loss + 0.2 * penalty(
                        "hinge", B if arm == "repeat" else S, v, Y, b
                    )
                if arm == "hybridShuffle":
                    loss = (
                        loss
                        + 0.2
                        * torch.nn.functional.binary_cross_entropy_with_logits(
                            v[j], teacher
                        )
                    )
            loss.backward()
            opt.step()
            losses.append(loss.item())
        hist[arm] = losses
        torch.save(m.state_dict(), d / f"{arm}.pt")
        evidence(x, y, replay(m, X)[0])
    prior = torch.load(src / "property.pt", weights_only=True)
    assert all(torch.equal(w, prior[k]) for k, w in m.state_dict().items())
    np.savez(d / "history.npz", support_ids=j, uniform_ids=u, **hist)


def run(panel):
    out = root(panel + "_student")
    out.mkdir()
    start = time.process_time()
    for s in seeds(panel):
        for a in range(2):
            fit(panel, s, a, out / f"{s}-{a}")
    print(panel, time.process_time() - start)
    rows = []
    for d in sorted(out.iterdir()):
        seed, a = map(int, d.name.split("-"))
        src = root(panel) / d.name
        audit = np.load(src / "audit.npz")
        X = bits(audit["ids"], 16 + (panel == "new"))
        m = net(X.shape[1], a)
        n = len(np.load(d / "history.npz")["support_ids"])
        for pt in sorted(d.glob("*.pt")):
            restore(m, d, pt.stem)
            z, _ = replay(m, X)
            rows.append(
                {
                    "seed": seed,
                    "arch": a,
                    "arm": pt.stem,
                    "shift": 100 * np.mean((z > 0) == audit["truth"]),
                    "support": n,
                }
            )
    save(panel + "_student", rows)


if __name__ == "__main__":
    run(sys.argv[1])
