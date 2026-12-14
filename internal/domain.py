"""Train-only finite design and witness acquisition."""

import csv
import time
from pathlib import Path

import numpy as np
import torch

from regional.train import bits, extract, net, replay, shortcut, target, update

OUT = Path("internal")
ROOT = Path("artifacts/lr05")
SEEDS = range(10101, 10117)
CAPS = [0, 0.005, 0.01, 0.02, 0.05]


def write(name, rows):
    with (OUT / f"{name}.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def generate(seed):
    q = (376 + 4 * (seed - 10101)) * 256 + np.arange(512)
    y = target(9101 if seed < 10109 else 9106, q)
    g = np.random.default_rng(seed)
    x = []
    for i in range(32):
        j = i // 16 * 256 + i % 16 + 16 * np.arange(16)
        x.append(g.choice(j[shortcut(3, q[j]) == (y[j[0]] ^ (g.random() >= 0.94))]))
    return q, np.array(x), y


def selections(x, y, z, N, grad, seed):
    start = time.process_time()
    idx = np.arange(len(z))
    p = z > 0
    wrong = p != y
    anchor = x[idx // 256 * 16 + idx % 16]
    edits = idx ^ anchor
    size = np.bitwise_count(edits)
    valid = wrong & ~wrong[anchor]
    mini = valid & N[idx // 256 * 16 + idx % 16, idx]
    assert np.all(mini <= valid)
    smallest = np.zeros(len(y), bool)
    for i in x:
        ids = np.flatnonzero((anchor == i) & valid)
        if ids.size:
            small = ids[size[ids] == size[ids].min()]
            assert mini[small].all()
            smallest[small] = True
            for j in ids:
                assert mini[j] == (
                    not any(t != j and (edits[t] & edits[j]) == edits[t] for t in ids)
                )
    perm = np.random.default_rng(seed).permutation(idx)
    pool = perm[valid[perm]]
    minimal = perm[mini[perm]]
    k = min(16, smallest.sum())
    if not k:
        return {}, [], {"status": "unsupported"}

    def diverse(rows):
        near = np.full(len(rows), 999)
        picked = []
        for _ in range(k):
            j = near.argmax()
            picked.append(rows[j])
            near = np.minimum(near, np.bitwise_count((rows ^ rows[j]) % 256))
            near[j] = -1
        return np.array(picked)

    distance = abs(z) / np.maximum(1e-12, np.linalg.norm(grad[:, 4:8], axis=1))
    # Independent matching permutation avoids coupling to the original tie order.
    other = np.random.default_rng([seed, 8]).permutation(pool)
    available = valid.copy()
    match = []
    for i in minimal[:k]:
        j = other[available[other] & (y[other] == y[i]) & (size[other] == size[i])][0]
        match.append(j)
        available[j] = False
    plans = {
        "uniform": pool[:k],
        "near": pool[np.argsort(size[pool], kind="stable")[:k]],
        "minimal": minimal[:k],
        "smallest": perm[smallest[perm]][:k],
        "gradient": pool[np.argsort(distance[pool], kind="stable")[:k]],
        "diverse": diverse(pool),
        "joint": diverse(minimal),
        "matched": np.array(match),
        "allMinimal": minimal,
        "allRandom": other[: len(minimal)],
    }
    cost = time.process_time() - start
    rows = []
    for key, c in plans.items():
        assert valid[c].all() and len(set(c)) == len(c)
        rows.append(
            {
                "seed": seed,
                "arm": key,
                "n": len(c),
                "pool": len(pool),
                "minimal": mini[c].mean(),
                "smallest": smallest[c].mean(),
                "edits": size[c].mean(),
                "margin": abs(z[c]).mean(),
                "linear": distance[c].mean(),
                "sources": len(set(anchor[c])),
                "mechanisms": len(set(edits[c])),
                "positive": y[c].mean(),
                "overlap": len(set(c) & set(minimal[:k])),
                "sharedCpu": cost,
            }
        )
    return plans, rows, {"valid": valid, "mini": mini, "smallest": smallest}


def parent(seed, d):
    torch.manual_seed(seed)
    q, x, y = generate(seed)
    m = net(17, 0)
    X = bits(q, 17)
    torch.save(m.state_dict(), d / "init.pt")
    hist = update(m, X, torch.tensor(y, dtype=torch.double), x, x, 120, 0.01)
    torch.save(m.state_dict(), d / "parent.pt")
    z, h = replay(m, X)
    terms, owners, R, N = extract(x, z)
    A = X.clone().requires_grad_()
    grad = torch.autograd.grad(m(A).sum(), A)[0].numpy()
    plans, rows, flags = selections(x, y, z, N, grad, seed)
    np.savez(
        d / "domain.npz",
        q=q,
        x=x,
        y=y,
        z=z,
        h=h,
        terms=terms,
        owners=owners,
        R=R,
        N=N,
        grad=grad,
        loss=hist,
        **flags,
    )
    return m, X, x, y, z, terms, owners, R, N, plans, rows
