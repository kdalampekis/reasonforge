from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softplus

from acquisition.core import B, I, X, primes

OUT = Path("direct")
ROOT = Path("artifacts/lr17")
ARMS = [
    "ordinary",
    "probability",
    "gradient",
    "counterexample",
    "semantic",
    "maximum",
    "single",
    "frozen",
    "fresh",
    "trigger",
    "shuffled",
    "projection",
    "constrained",
    "formal",
]
MENU = ["ordinary", "counterexample", "semantic", "fresh", "projection"]
GROUP = ["fresh", "trigger", "frozen", "shuffled", "single"]


def panel():
    seen = set()
    for seed in range(18001, 18025):
        rng = np.random.default_rng(seed)
        family = (seed - 18001) // 8
        while True:
            perm = rng.permutation(6)
            a, b, c, d, e, _f = (B[:, perm] ^ rng.integers(2, size=6)).T
            truth = a | (b & d) | [0, (1 - d) & e, b & e][family]
            if truth.tobytes() not in seen:
                break
        seen.add(truth.tobytes())
        context = a + 2 * b + 4 * d + 8 * e
        pool = rng.permutation(I[np.isin(context, rng.permutation(16)[:12])])
        u = np.array(
            [
                rng.choice(pool[(context[pool] == i) & (c[pool] == truth[pool])])
                for i in np.unique(context[pool])
            ]
        )
        rules = np.array([a, b & d], bool)
        bits = 1 << perm[[2, 5]]
        yield seed, truth, pool, u, rules, bits


def cover(r):
    return (I[None, :] & r[:, 0, None]) == r[:, 1, None]


def predict(m):
    with torch.no_grad():
        return m(X).flatten().numpy() > 0


def legitimate(r, rules):
    return (r[:, 2] == 1) & np.all(~cover(r) | rules.any(0), axis=1)


def edges(p, pool, bit):
    return p[pool] != p[pool ^ bit]


def stats(before, after, pool, u, y, rules, bit):
    old = primes(before)
    new = primes(after)

    def valid(r):
        return cover(r)[legitimate(r, rules)]

    a, b = valid(old), valid(new)
    kept = after[a.any(0) & np.isin(I, pool)].all()
    c = cover(old)
    defect = (c[:, u] & (old[:, 2, None] != y)).any(1)
    lost = (c[:, pool] & (old[:, 2, None] != after[pool])).any(1)
    built = sum(not before[pool[r[pool]]].all() for r in b if r[pool].any())
    gain = np.sum(before[u] != y) - np.sum(after[u] != y)
    regression = np.sum((before[u] == y) & (after[u] != y))
    migration = np.sum(~edges(before, pool, bit) & edges(after, pool, bit)) // 2
    return np.array(
        [gain + regression, regression, int(kept), sum(lost & defect), built, migration]
    )


def weights(kind, m, u, y):
    t = torch.as_tensor(2 * y - 1, dtype=torch.double)
    x = X[u].requires_grad_()
    logits = m(x).flatten()
    if kind == "gradient":
        w = torch.autograd.grad(logits.sum(), x)[0].norm(dim=1)
    elif kind == "probability":
        w = torch.sigmoid(-logits.detach() * t)
    else:
        w = (logits.detach() * t <= 0).double()
    return 1 + w


def acquire(kind, m, u, y, pool, r, bit, seed):
    v = pool[~np.isin(pool, u)]
    x = X[v].requires_grad_()
    z = m(x).flatten()
    margin = z.detach().abs().numpy()
    score = -margin
    if kind == "gradient":
        score = torch.autograd.grad(z.sum(), x)[0].norm(dim=1).numpy()
    if kind in ["semantic", "maximum", "projection"]:
        score = edges(predict(m), v, bit) * 100 - margin
    if kind in GROUP:
        mask = rename(r, u, y, seed) if kind == "shuffled" else cover(r)
        bad = (mask[:, u] & (r[:, 2, None] != y)).any(1)
        score = mask[:, v].T @ (bad.astype(float) + 0.1) - 0.001 * margin
    return v[np.argsort(-score, kind="stable")[:3]]


def rename(r, u, y, seed):
    rng = np.random.default_rng(seed)
    ix = I.copy()
    for k in [0, 1]:
        v = u[y == k]
        ix[v] = rng.permutation(v)
    rest = I[~np.isin(I, u)]
    ix[rest] = rng.permutation(rest)
    return cover(r)[:, ix]


def groups(kind, r, u, y, seed):
    a = rename(r, u, y, seed) if kind == "shuffled" else cover(r)
    return a[:, u]


def step(m, u, y, pool, rules, bit, kind, r, novel, seed, n=8):
    t = torch.as_tensor(2 * y - 1, dtype=torch.double)
    w = (
        weights(kind, m, u, y)
        if kind in ["probability", "gradient", "counterexample"]
        else None
    )
    ix = [pool[q[pool]] for q in rules if q[pool].any()]
    mask = groups(kind, r, u, y, seed)
    mask = torch.from_numpy(mask[mask.any(1)])
    active = cover(novel) if len(novel) else []
    if kind == "trigger":
        ix.extend(pool[q[pool]] for q in active if q[pool].any())
    params = list(m.parameters())
    proj = 0
    for _ in range(n):
        z = m(X).flatten()
        loss = softplus(-z[u] * t)
        obj = (loss * w).mean() if w is not None else loss.mean()
        if kind in GROUP + ["semantic", "maximum", "projection"]:
            reg = (
                torch.stack([softplus(-z[v]).amax() for v in ix]).mean()
                if ix
                else z.sum() * 0
            )
            reg = reg + (z[pool].sigmoid() - z[pool ^ bit].sigmoid()).square().mean()
            if kind == "maximum":
                reg = reg + loss.amax()
            if kind in GROUP and len(mask):
                reg = (
                    reg
                    + loss.expand(len(mask), -1)
                    .masked_fill(~mask, -torch.inf)
                    .amax(1)
                    .mean()
                )
            if kind == "projection":
                g = torch.autograd.grad(obj, params, retain_graph=True)
                h = torch.autograd.grad(reg, params)
                dot = sum((a * b).sum() for a, b in zip(g, h, strict=True))
                scale = min(
                    0.0, float(dot) / (1e-14 + float(sum((b * b).sum() for b in h)))
                )
                proj += int(scale < 0)
                grad = [a - scale * b for a, b in zip(g, h, strict=True)]
            else:
                grad = list(torch.autograd.grad(obj + reg, params))
        else:
            grad = list(torch.autograd.grad(obj, params))
        assert torch.isfinite(obj)
        with torch.no_grad():
            for p, g0 in zip(params, grad, strict=True):
                p.add_(g0, alpha=-0.2)
    return proj
