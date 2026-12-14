import csv
from pathlib import Path

import numpy as np

from learning.formal import minimal

ROOT = Path("artifacts/lr11")
OUT = Path("mechanisms")
I = np.arange(512)
J = I[:256]
BITS = (I[:, None] >> np.arange(9)) & 1
COUNTS = [1, 2, 3, 4, 8]
ARMS = ["ordinary", "aug", "sep", "inv", "combined", "shuffled", "first", "complete"]


def save(name, data):
    with (OUT / (name + ".csv")).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def primes(p):
    # Encode output sets by bitwise union. Ternary digit 2 frees one literal.
    c = (1 << p.astype(np.int8)).reshape((2,) * 9)
    for j in range(9):
        c = np.concatenate([c, np.bitwise_or.reduce(c, axis=j, keepdims=True)], axis=j)
    valid = c != 3
    for j in range(9):
        a = np.moveaxis(valid, j, 0)
        a[:2] &= np.take(c, 2, axis=j) == 3
    ix = np.argwhere(valid)
    b = 1 << np.arange(8, -1, -1)
    return np.column_stack([(ix != 2) @ b, (ix == 1) @ b, c[valid] - 1])


def covers(P, x):
    return (x[:, None] & P[:, 0]) == P[:, 1]


def make(m, k, offset=0):
    seed = 110000 + 100 * m + k + offset
    rng = np.random.default_rng(seed)
    polarity = int(rng.integers(256))
    best = np.inf
    chosen = None
    for trial in range(240):
        width = 1 + k % 5 if m == 1 else int(rng.integers(2, 6))
        if m == 1:
            t = rng.choice(J[np.bitwise_count(J) == width], 1)
        elif k == 2 and m < 8:
            idx = rng.permutation(8)
            t = sum(1 << j for j in idx[:4]) | (1 << idx[4 : 4 + m])
        elif k == 0 and m < 8:
            width = 8 // m
            t = np.array(
                [
                    sum(1 << j for j in row)
                    for row in rng.permutation(8)[: m * width].reshape(m, width)
                ]
            )
        else:
            t = rng.choice(J[np.bitwise_count(J) == width], m, replace=False)
        h = ((J[:, None] ^ polarity) & t) == t
        n = h.sum(1)
        pos = (n > 0).sum()
        if pos > 220:
            continue
        overlap = (
            np.mean(
                [
                    (int(a) & int(b)).bit_count() / (int(a) | int(b)).bit_count()
                    for a in t
                    for b in t
                    if a < b
                ]
            )
            if m > 1
            else 0.0
        )
        score = abs(pos / 256 - 0.5) + abs(overlap - [0, 0.25, 0.65][k % 3])
        if score < best:
            best = score
            chosen = t, h, overlap
        if m == 1 or (k in [0, 2] and m < 8):
            break
    assert chosen is not None
    t, h, overlap = chosen
    n = h.sum(1)
    y = (n > 0).astype(int)
    truth = primes(np.tile(y, 2))
    assert set(map(tuple, truth[truth[:, 2] == 1, :2])) == {
        (a, a & ~polarity) for a in t
    }
    groups = [rng.permutation(J[(n == 1) & col]) for col in h.T]
    common = rng.permutation(J[n > 1])
    negative = rng.permutation(J[n == 0])
    rare = k % 2 == 1 and m > 1
    pools = [list(g[1:]) for g in groups]
    extra = list(common[1:])
    posrows: list[int] = []
    while len(posrows) < 32:
        size = len(posrows)
        for j, g in enumerate(pools):
            if g and not (rare and j == 0 and size > 0):
                posrows.append(g.pop())
        if extra:
            posrows.append(extra.pop())
        if len(posrows) == size:
            break
    posrows = posrows[:32]
    train = []
    for i in range(32):
        train.extend(
            [
                posrows[i] if i < len(posrows) else negative[33 + i - len(posrows)],
                negative[i + 1],
            ]
        )
    u = np.array(train)
    assert len(np.unique(u)) == 64
    s = y[u] ^ (rng.random(64) < 0.1)
    copies = [0, 1, 2, 4, 8][k // 2]
    X = np.column_stack([BITS[:, :8], BITS[:, 8, None] * (np.arange(8) < copies)])
    return seed, X, np.tile(y, 2), u + 256 * s, h, t, overlap, rare, copies, truth


def relations(tr, labels, seed):
    # Invariant paired labels imply no prime needs S. Only training rows enter.
    diff = labels[:, None] != labels
    inside = []
    for i, x in enumerate(tr):
        flip = tr[diff[i]] ^ x
        terms = minimal(((J[:, None] & flip) != 0).all(1))
        a = ((tr[:, None] ^ x) & terms) == 0
        inside.append([a[:, 0], a.any(1)])
    masks = {"sep": diff, "combined": diff}
    for j, name in enumerate(["first", "complete"]):
        b = np.array(inside)[:, j]
        masks[name] = ~(b | b.T)
        assert (masks[name] >= diff).all()
    rng = np.random.default_rng(seed)
    perm = np.arange(len(tr))
    for y in [0, 1]:
        ix = np.flatnonzero(labels == y)
        perm[ix] = rng.permutation(ix)
    masks["shuffled"] = masks["complete"][perm[:, None], perm]
    return masks
