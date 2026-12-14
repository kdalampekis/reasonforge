"""Paired CPU learning pilot. Search sees only training rows and frozen train-tag cubes."""

import copy
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from formal import reasons
from torch import nn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.set_default_dtype(torch.float64)
loss = nn.BCEWithLogitsLoss()
modes = [
    "random",
    "counter",
    "single",
    "gradient",
    "mixed",
    "adversarial",
    "verified",
    "one",
    "two",
    "union",
    "complete",
    "necessary",
]


def bits(ids):
    return torch.tensor(((np.asarray(ids)[:, None] >> np.arange(11)) & 1).astype(float))


def truth(x):
    return ((x & 3 == 3) | (x & 12 == 12)).astype(int)


def check(x):
    return int(bool((x & 1 and x & 2) or (x & 4 and x & 8)))


def shortcut(t, x):
    a, b, c, d = [x >> i & 1 for i in range(4, 8)]
    return [a, (a & b) | (c & d), (a | b) & (c | d), np.where(x & 1, a & b, c | d)][t]


def data(seed, t):
    g = np.random.default_rng(seed)
    tags = g.permutation(8)
    rows = []
    for tag in tags[:4]:
        for u in range(16):
            xs = 256 * tag + u + 16 * np.arange(16)
            rows.append(
                g.choice(xs[shortcut(t, xs) == (truth(xs) ^ (g.random() >= 0.94))])
            )
    x = np.array(rows)
    return tags, x, truth(x), g


def model():
    return nn.Sequential(
        nn.Linear(11, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
        nn.Flatten(0),
    )


def fit(m, x, y, arm, extra=None):
    X = bits(x).requires_grad_(arm == "rrr")
    Y = torch.tensor(y, dtype=torch.float64)
    opt = torch.optim.Adam(m.parameters(), lr=0.01 if arm == "parent" else 0.003)
    weights = 1 + 4 * ((m(X).detach() > 0) != Y).double()
    if extra is not None:
        Z = bits(extra[:, 0])
        T = torch.tensor(extra[:, 1], dtype=torch.float64)
    logs = []
    for _ in range(120 if arm == "parent" else 50):
        opt.zero_grad()
        z = m(X)
        obj = loss(z, Y)
        if extra is not None:
            obj = (obj + loss(m(Z), T)) / 2
        if arm == "error":
            obj = (
                nn.functional.binary_cross_entropy_with_logits(z, Y, reduction="none")
                * weights
            ).sum() / weights.sum()
        if arm == "rrr":
            d = torch.autograd.grad(
                (nn.functional.logsigmoid(z) + nn.functional.logsigmoid(-z)).sum(),
                X,
                create_graph=True,
            )[0]
            obj = obj + 0.1 * d[:, 4:8].square().mean()
        obj.backward()
        opt.step()
        logs.append(obj.item())
    assert np.isfinite(logs).all()
    return logs


def replay(m, ids):
    X = bits(ids)
    z = m(X).detach().numpy()
    v = X.numpy()
    for layer in m:
        if isinstance(layer, nn.Linear):
            v = v @ layer.weight.detach().numpy().T + layer.bias.detach().numpy()
        if isinstance(layer, nn.ReLU):
            v = np.maximum(v, 0)
    assert np.isfinite(z).all() and np.array_equal(z > 0, v.ravel() > 0)
    return z


def extract(m, x):
    tags = np.unique(x >> 8)
    z = {tag: replay(m, tag * 256 + np.arange(256)) for tag in tags}
    fam = [reasons(z[i >> 8] > 0, i % 256) for i in x]
    return z, fam


def propose(m, x, y, g, z, fam):
    X = bits(x).requires_grad_()
    grad = torch.autograd.grad(m(X).sum(), X)[0].detach().abs().numpy()
    out: dict = {a: [] for a in modes}
    menus = []
    for j, i in enumerate(x):
        tag = i >> 8
        h = i % 256
        s, n = fam[j]
        donor = g.choice(np.flatnonzero(((x >> 8) == tag) & (y != y[j])))
        vals = z[tag]
        for src in (j, donor):
            target = int(y[src])
            flip = int(vals[h] > 0) == target
            edits = g.permutation(
                [a << 4 for a in range(16) if a.bit_count() == 1 + j % 3]
            )
            base = (i ^ x[src]) & 15
            masks = edits ^ base
            menus.append([int(src), *map(int, masks)])
            scores = vals[h ^ masks]
            gradscore = [
                sum(grad[j, k] for k in range(4, 8) if e >> k & 1) for e in edits
            ]

            def interaction(e, h=h, vals=vals):
                active = [1 << k for k in range(4, 8) if e >> k & 1]
                return sum(abs(vals[h ^ a] - vals[h]) for a in active) + sum(
                    abs(vals[h ^ a ^ b] - vals[h ^ a] - vals[h ^ b] + vals[h])
                    for a in active
                    for b in active
                    if a < b
                )

            def region(terms, ms=masks, flip=flip):
                return [any((d & a) == 0 for a in terms) != flip for d in ms]

            ranks = {
                "random": [1] * len(masks),
                "gradient": gradscore,
                "mixed": [interaction(e) for e in edits],
                "adversarial": scores * (1 - 2 * target),
                "verified": (scores > 0) != target,
                "one": region(s[:1]),
                "two": region(s[:2]),
                "union": region([int(np.bitwise_or.reduce(s))]),
                "complete": region(s),
                "necessary": [
                    2 if flip and d in n else int(any(d & a == a for a in n) == flip)
                    for d in masks
                ],
            }
            for a in modes:
                mask = (
                    base ^ 240
                    if a == "counter"
                    else base ^ (16 << int(grad[j, 4:8].argmax()))
                    if a == "single"
                    else int(masks[np.argmax(ranks[a])])
                )
                q = int(i) ^ mask
                assert (
                    q >> 8 == tag and (q & 15) == (x[src] & 15) and check(q) == target
                )
                outside = all(mask & reason for reason in s)
                wrong = int((vals[q % 256] > 0) != target)
                out[a].append(
                    [
                        q,
                        target,
                        j,
                        int(src),
                        mask,
                        wrong,
                        int(outside),
                        int((vals[q % 256] > 0) != (vals[h] > 0)),
                        int(mask in n),
                        int(flip),
                    ]
                )
    return {a: np.array(v) for a, v in out.items()}, menus


def train(d, seed, t):
    d.mkdir()
    torch.manual_seed(seed)
    tags, x, y, g = data(seed, t)
    parent = model()
    aug: dict = {}
    logs = {}
    duration = {}
    for arm in ["parent", "continue", "rrr", "error", *modes]:
        start = time.perf_counter()
        m = parent if arm == "parent" else copy.deepcopy(parent)
        logs[arm] = fit(m, x, y, arm, aug[arm] if arm in modes else None)
        mid = time.perf_counter()
        torch.save(m.state_dict(), d / f"{arm}.pt")
        z, fam = extract(m, x)
        (d / f"{arm}.json").write_text(json.dumps(fam))
        np.save(d / f"{arm}.npy", np.stack([z[q] for q in sorted(z)]))
        end = time.perf_counter()
        if arm == "parent":
            aug, menus = propose(m, x, y, g, z, fam)
            np.savez(d / "train.npz", tags=tags, x=x, y=y, **aug)
            (d / "menus.json").write_text(json.dumps(menus))
        duration[arm] = [mid - start, end - mid, time.perf_counter() - end]
    (d / "fit.json").write_text(json.dumps([logs, duration]))


def evaluate(d, t):
    with np.load(d / "train.npz") as f:
        tags, x = f["tags"], f["x"]
    ids = np.concatenate([256 * k + np.arange(256) for k in tags[-2:]])
    assert not set(ids >> 8) & set(x >> 8)
    y = truth(ids)
    assert list(y) == [check(q) for q in ids]
    a = shortcut(t, ids)
    same = a == y
    keys = ids & ~240
    weight = np.array(
        [
            (0.94 if good else 0.06) / sum((keys == u) & (same == good))
            for u, good in zip(keys, same, strict=True)
        ]
    )
    saved = {"ids": ids, "y": y, "a": a, "weight": weight}
    metrics = {}
    for arm in ["parent", "continue", "rrr", "error", *modes]:
        m = model()
        m.load_state_dict(torch.load(d / f"{arm}.pt", weights_only=True))
        z = replay(m, ids)
        saved[arm] = z
        pred = z > 0
        good = pred == y
        if arm == "parent":
            old = good
        variation = np.array(
            [np.ptp(pred[keys == u].astype(int)) for u in np.unique(keys)]
        )
        rel = np.array([truth(ids ^ (1 << i)) != y for i in range(4)])
        insensitive = np.array(
            [pred == pred[np.arange(len(ids)) ^ (1 << i)] for i in range(4)]
        )
        fam = json.loads((d / f"{arm}.json").read_text())
        protected = np.array([any(r & 240 == 0 for r in s) for s, n in fam])
        if arm == "parent":
            initial = protected
            prior = variation
        metrics[arm] = [
            float(v)
            for v in [
                good.mean(),
                np.average(good, weights=weight),
                min(
                    good[(y == c) & (a == k)].mean() for c in range(2) for k in range(2)
                ),
                (old & ~good).mean(),
                (~old & good).mean(),
                variation.mean(),
                insensitive[rel].mean(),
                ((~good) & (abs(z) > np.log(9))).mean(),
                protected.mean(),
                (initial & ~protected).mean(),
                ((prior == 0) & (variation == 1)).mean(),
            ]
        ]
    np.savez(d / "evaluation.npz", **saved)
    (d / "metrics.json").write_text(json.dumps(metrics))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir()
    jobs = [
        (root / f"{seed}-{t}", seed, t) for seed in range(4701, 4709) for t in range(4)
    ]
    for job in jobs:
        train(*job)
        print("trained", job[0], flush=True)
    for d, _, t in jobs:
        evaluate(d, t)
    print(
        "complete",
        time.process_time(),
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
