import csv
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import torch
from torch import nn

from learning.formal import reasons

OUT = Path("acquisition")
ROOT = Path("artifacts/lr12")
I = np.arange(64)
B = (I[:, None] >> np.arange(6)) & 1
X = torch.tensor(2 * B - 1, dtype=torch.double)
ARMS = ["random", "margin", "committee", "entropy", "prime", "necessary", "combined"]


def save(name, rows):
    with (OUT / (name + ".csv")).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def family():
    terms = [
        (int(m), int(a))
        for m in I
        if 1 <= int(m).bit_count() <= 2
        for a in I
        if a & m == a
    ]
    values = [(I & m) == a for m, a in terms]
    tables: dict = {}
    for i, j in combinations_with_replacement(range(len(terms)), 2):
        y = values[i] | values[j]
        if not y.all():
            tables.setdefault(y.tobytes(), (y, [terms[i], terms[j]]))
    return np.stack([z[0] for z in tables.values()]), [z[1] for z in tables.values()]


F, FORM = family()
TARGETS = np.random.default_rng(12000).choice(len(F), 40, replace=False)


def net(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 1)).double()


def train(m, d, steps, extra=()):
    u = list(d)
    y = torch.tensor([d[i] for i in u], dtype=torch.double)
    opt = torch.optim.Adam(m.parameters(), lr=0.04)
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(m(X[u]).flatten(), y)
        if extra:
            loss = loss + nn.functional.binary_cross_entropy_with_logits(
                m(X[list(extra)]).flatten(),
                torch.tensor([d[i] for i in extra], dtype=torch.double),
            )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()


def logits(m):
    return m(X).detach().numpy().flatten()


def version(d):
    return F[(F[:, list(d)] == list(d.values())).all(1)]


def entropy(p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def primes(p):
    # All maximal monochromatic cubes of either sign.
    z = (1 << p.astype(int)).reshape((2,) * 6)
    for j in range(6):
        z = np.concatenate([z, np.bitwise_or.reduce(z, j, keepdims=True)], j)
    ok = z != 3
    for j in range(6):
        np.moveaxis(ok, j, 0)[:2] &= np.take(z, 2, axis=j) == 3
    a = np.argwhere(ok)
    weights = 1 << np.arange(5, -1, -1)
    return np.column_stack([(a != 2) @ weights, (a == 1) @ weights, z[ok] - 1])


def members(r, pool):
    m, a, _ = r
    return pool[(pool & m) == a]


def state(r, pool, d):
    u = members(r, pool)
    seen = [d[int(i)] for i in u if i in d]
    if any(y != r[2] for y in seen):
        return "defective"
    if not seen:
        return "unknown"
    return "legitimate" if len(seen) == len(u) else "partial"


def posterior(r, pool, v):
    u = members(r, pool)
    if not len(u):
        raise ValueError("empty region")
    return float((v[:, u] == r[2]).all(1).mean())


def select(mode, z, d, pool, v, rng):
    u = pool[~np.isin(pool, list(d))]
    p = z > 0
    prob = v.mean(0)
    ig = entropy(prob)
    ig[(prob == 0) | (prob == 1)] = 0
    score = ig.copy()
    count = np.zeros(64)
    endpoints = np.zeros(64)
    if mode == "random":
        score = rng.random(64)
    if mode == "margin":
        score = -abs(z)
    if mode == "committee":
        score = entropy(v[rng.choice(len(v), 11)].mean(0))
    if mode in ["prime", "combined"]:
        for r in primes(p):
            if state(r, pool, d) != "defective":
                count[members(r, pool)] += 1
        score += ig * count * np.where(p, 1 - prob, prob)
    if mode in ["necessary", "combined"]:
        for x in list(d)[:8]:
            _, n = reasons(p, x)
            endpoints[x ^ np.asarray(n, dtype=int)] += 1 / 8
        score += ig * endpoints
    i = int(u[score[u].argmax()])
    return i, {
        "ig": ig[i],
        "prob": prob[i],
        "confidence": 1 / (1 + np.exp(-abs(z[i]))),
        "score": score[i],
        "eligible": count[i],
        "endpoint": endpoints[i],
    }
