import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from acquisition.core import B, I, X, entropy, members, net, primes, state
from openworld.prior import save

ROOT = Path("artifacts/lr15")
ARMS = [
    "random",
    "margin",
    "committee",
    "entropy",
    "consensus",
    "formal",
    "hybrid",
    "agnostic",
    "open",
]
KINDS = ["inside", "extra", "xor", "interaction", "missing"]
HIDDEN = X[I % 32]


def grammar(n, width, count):
    terms = [i for i in range(1, 1 << n) if i.bit_count() <= width]
    rows = []
    for k in range(1, count + 1):
        for t in combinations(terms, k):
            if any((i & j) in [i, j] for i, j in combinations(t, 2)):
                continue
            rows.append(((I[:, None] & t) == t).any(1))
    if width > 2:
        for i, j in combinations(range(n), 2):
            z = B[:, i] ^ B[:, j]
            rows.append(z)
            for l in set(range(n)) - {i, j}:
                rows.append(z | B[:, l])
    return np.unique(np.array(rows, bool), axis=0)


H = grammar(5, 2, 2)
G = grammar(5, 3, 3)
L = grammar(6, 3, 3)
ALT = G[[row.tobytes() not in {a.tobytes() for a in H} for row in G]]


def targets():
    rng = np.random.default_rng(15000)
    for kind in KINDS:
        for k in range(20):
            seed = 15001 + 20 * KINDS.index(kind) + k
            a, b, c, d, e = B[:, rng.permutation(5)].T
            if kind == "inside":
                y = H[rng.integers(len(H))]
            if kind == "extra":
                y = (a & b) | (b & c) | (d & e)
            if kind == "xor":
                y = (a ^ b) | c
            if kind == "interaction":
                y = (a & b & c) | d
            if kind == "missing":
                y = (a & B[:, 5]) | b
            assert (H == y).all(1).any() == (kind == "inside")
            order = np.random.default_rng(seed).permutation(64)
            yield seed, kind, y.astype(int), order[:48], order[48:]


def fit(m, x, d, steps, parent=None):
    u = list(d)
    opt = torch.optim.Adam(m.parameters(), lr=0.04)
    offset = parent[u] if parent is not None else 0
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            m(x[u]).flatten() + offset,
            torch.tensor(list(d.values()), dtype=torch.double),
        )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()


def errors(f, d):
    return (f[:, list(d)] != list(d.values())).sum(1)


def posterior(d):
    # Prior 60/30/10. Unknown model is uniform over all binary label tables.
    base = H[errors(H, d) == 0]
    alt = ALT[errors(ALT, d) == 0]
    w = np.array(
        [0.6 * len(base) / len(H), 0.3 * len(alt) / len(ALT), 0.1 * 2.0 ** (-len(d))]
    )
    w /= w.sum()
    pred = w[2] * np.full(64, 0.5)
    for weight, f in zip(w[:2], [base, alt], strict=True):
        if len(f):
            pred += weight * f.mean(0)
    pred[list(d)] = list(d.values())
    return w, pred


def select(mode, d, z, pool, rng):
    u = pool[~np.isin(pool, list(d))]
    a = errors(H, d)
    v = H[a == 0]
    p = v.mean(0) if len(v) else np.average(H, axis=0, weights=0.1 ** (a - a.min()))
    info = entropy(p)
    if mode == "hybrid":
        mode = ["formal", "entropy", "consensus"][(len(d) - 6) % 3]
    if mode == "random":
        score = rng.random(64)
    if mode == "margin":
        score = -abs(z)
    if mode == "entropy":
        score = info
    if mode == "committee":
        subset = v if len(v) else H[a <= a.min() + 1]
        score = entropy(subset[rng.choice(len(subset), 11)].mean(0))
    if mode == "agnostic":
        # Disagreement over the one-mistake empirical risk confidence set.
        score = entropy(H[a <= a.min() + 1].mean(0))
    if mode == "open":
        score = entropy(posterior(d)[1])
    if mode in ["consensus", "formal"]:
        dist = np.bitwise_count((I[:, None] ^ list(d)) & 31).min(1) / 5
        conflict = np.abs((z > 0).astype(float) - p)
        if mode == "consensus":
            score = 3 * ((p == 0) | (p == 1)) + conflict + 0.25 * dist
        else:
            weight = np.zeros(64)
            for r in primes(z > 0):
                if state(r, pool, d) != "defective":
                    weight[members(r, pool)] += 1
            score = weight * (0.1 + conflict + 0.25 * dist)
    i = int(u[score[u].argmax()])
    return i, float(p[i]), float(score[i])


def main():
    ROOT.mkdir()
    records = []
    summary = []
    for seed, kind, y, pool, test in targets():
        d0 = {int(i): int(y[i]) for i in pool[:6]}
        parent = net(seed)
        fit(parent, HIDDEN, d0, 40)
        path = ROOT / str(seed)
        path.mkdir()
        torch.save(parent.state_dict(), path / "parent.pt")
        np.savez(path / "task.npz", pool=pool, test=test, y=y)
        for arm in ARMS:
            key = {"seed": seed, "kind": kind, "arm": arm}
            d = d0.copy()
            rng = np.random.default_rng(seed + 500)
            m = net(seed)
            m.load_state_dict(parent.state_dict())
            first = 11
            trace = []
            for t in range(11):
                z = m(HIDDEN).detach().numpy().flatten()
                trace.append(z)
                size = (errors(H, d) == 0).sum()
                if not size:
                    first = min(first, t)
                if t == 10:
                    break
                start = time.perf_counter()
                i, p, score = select(arm, d, z, pool, rng)
                elapsed = time.perf_counter() - start
                w, r = posterior(d)
                d[i] = int(y[i])
                records.append(
                    dict(
                        **key,
                        t=t,
                        n=size,
                        i=i,
                        label=y[i],
                        closed=p,
                        open=r[i],
                        unknown=w[2],
                        unanimous=int(size > 0 and p in [0, 1]),
                        score=score,
                        seconds=elapsed,
                    )
                )
                fit(m, HIDDEN, d, 10)
            np.savez(path / (arm + ".npz"), u=list(d), labels=list(d.values()), z=trace)
            torch.save(m.state_dict(), path / (arm + ".pt"))
            summary.append(
                dict(
                    **key,
                    first=first,
                    rejected=int(first <= 10),
                    versions=size,
                    unknown=posterior(d)[0][2],
                )
            )
        if seed % 20 == 0:
            print(seed, flush=True)
    save("history", records)
    save("detection", summary)


if __name__ == "__main__":
    main()
