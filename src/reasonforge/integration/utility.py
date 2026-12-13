"""Frozen design 042. No evaluation distribution or outcome is a selector input."""

import copy

import numpy as np
import torch
from torch.nn import functional as F

from ..core import bits
from ..discovery.search import edits, explain
from ..solver import exact
from ..training import quantize

SLOTS = 192
BASE = (
    "depth",
    "class",
    "size",
    "minimal",
    "severity",
    "anchor_margin",
    "displacement",
    "norm",
    "log_probability",
    "gradient_norm",
    "pool_alignment",
    "train_alignment",
)
FEATURES = BASE + tuple("deep_" + n for n in BASE)


def partition(stage):
    sources = (
        np.random.default_rng(4202)
        .permutation(1024)
        .reshape(2, 512)[{"development": 0, "transfer": 1}[stage]]
    )
    return tuple(np.split(sources, [300, 400]))


def expand(src):
    return (src[:, None] + 1024 * np.arange(64)).ravel()


def inputs(ids, perm):
    return ((ids[:, None] >> perm) & 1).astype(np.int64)


def labels(ids):
    return (((ids & 3) == 3) | ((ids & 12) == 12) | ((ids & 48) == 48)).astype(np.int64)


def disagreement(ids):
    x = inputs(ids, np.arange(10, 16)).reshape(-1, 2, 3)
    return (x.sum(2) >= 2) != labels(ids)[:, None]


def design(stage, seed):
    train, repair, _ = partition(stage)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(16)
    pop = expand(train)
    w = np.prod(np.where(disagreement(pop), 0.03, 0.97), axis=1)
    draws = rng.choice(pop, 4096, p=w / w.sum())
    choices = expand(repair)
    return perm, draws, rng.permutation(choices[~disagreement(choices).any(1)])


def rank(masks, flip, rng):
    _, mins = explain(masks, flip, 16)
    minimal = np.isin(masks, mins)
    groups = [
        rng.permutation(np.flatnonzero(flip & f)).tolist() for f in [minimal, ~minimal]
    ]
    order: list[int] = []
    while len(order) < 8 and any(groups):
        for g in groups:
            if g and len(order) < 8:
                order.append(g.pop())
    return order, minimal


def acquire(net, perm, centers, allowed, seed):
    masks = edits(16, 3)
    delta = bits(16)[masks][:, np.argsort(perm)] @ (1 << np.arange(16))
    layers = quantize(net)
    rng = np.random.default_rng(seed + 901)
    events = []
    queries = 0
    for center in centers:
        ids = center ^ delta
        legal = np.isin(ids % 1024, allowed)
        ids = ids[legal]
        pred = exact(inputs(ids, perm), layers).argmax(1)
        assert pred[0] == labels(center)
        queries += len(ids)
        chosen, small = rank(masks[legal], pred != pred[0], rng)
        for k in chosen:
            target = int(ids[k])
            valid = target % 1024 == center % 1024
            if valid:
                # Replay the semantic failure using a separate formula.
                truth = int(any((target >> b) & 3 == 3 for b in (0, 2, 4)))
                assert truth == pred[0] and pred[k] != truth
            events.append([int(center), target, bool(small[k]), bool(valid)])
    return events, queries


def pool(events):
    return np.array([e[:3] for e in events if e[3]], dtype=np.int64).reshape(-1, 3)


def features(net, perm, draws, candidates, depth):
    if not len(candidates):
        return np.empty((0, len(FEATURES)))
    a, b, m = candidates.T
    x = torch.Tensor(inputs(draws, perm))
    y = torch.tensor(labels(draws))
    u = torch.Tensor(inputs(a, perm))
    v = torch.Tensor(inputs(b, perm))
    t = torch.tensor(labels(b))

    def grad(x, y):
        g = torch.autograd.grad(F.cross_entropy(net(x), y), list(net.parameters()))
        return torch.cat([p.flatten() for p in g])

    train = grad(x, y)
    gradients = torch.stack([grad(i[None], j[None]) for i, j in zip(v, t, strict=True)])
    with torch.no_grad():

        def margin(z):
            logits = net(z)
            return (logits[:, 1] - logits[:, 0]) * (2 * t - 1)

        h = net[:-1](v)
        p = (x.sum(0) + 1) / (len(x) + 2)
        data = np.column_stack(
            [
                np.full(len(a), depth),
                t,
                (u != v).sum(1),
                m,
                -margin(v),
                margin(u),
                (h - net[:-1](u)).norm(dim=1),
                h.norm(dim=1),
                (v * p.log() + (1 - v) * (1 - p).log()).sum(1),
                gradients.norm(dim=1),
                F.cosine_similarity(gradients, gradients.mean(0)),
                F.cosine_similarity(gradients, train),
            ]
        )
    return np.column_stack([data, data * depth])


def center(x):
    return x - x.mean(axis=0) if len(x) else x.copy()


def ridge(blocks):
    parts = [
        (center(x) / len(x) ** 0.5, center(y) / len(x) ** 0.5)
        for x, y in blocks
        if len(x)
    ]
    x = np.concatenate([v[0] for v in parts])
    y = np.concatenate([v[1] for v in parts])
    scale = np.sqrt((x * x).sum(0) / len(parts))
    scale[scale < 1e-10] = 1.0
    z = x / scale
    beta = np.linalg.solve(z.T @ z + np.eye(z.shape[1]), z.T @ y)
    return beta / scale


def policies(candidates, scores, seed):
    n = len(candidates)
    tie = np.random.default_rng(seed + 902).random(n)
    size = np.array([int(a ^ b).bit_count() for a, b, _ in candidates])
    return {
        "all": np.arange(n),
        "random": np.argsort(tie)[:8],
        "minimal": np.lexsort((tie, size, -candidates[:, 2]))[:8],
        "learned": np.lexsort((tie, -scores))[:8],
        "continued": np.array([], int),
    }


class Repair:
    def __init__(self, net, perm, draws, candidates, seed):
        self.net = net
        self.n = len(candidates)
        if self.n > SLOTS:
            raise ValueError("capacity")
        # Inactive rows have zero gradient. Padded slots repeat a training row.
        ids = np.full(SLOTS, draws[0], dtype=int)
        ids[: self.n] = candidates[:, 1]
        self.v = torch.Tensor(inputs(ids, perm))
        self.t = torch.tensor(labels(ids))
        b = draws[
            np.random.default_rng(seed + 903).integers(len(draws), size=(40, 128))
        ]
        x = inputs(b.ravel(), perm)
        self.x = torch.Tensor(x).reshape(40, 128, 16)
        self.y = torch.tensor(labels(b))
        self.good = (
            torch.tensor(exact(x, quantize(net)).argmax(1)).reshape(40, 128) == self.y
        )
        with torch.no_grad():
            self.teacher = net(self.x)

    def fit(self, selected):
        if any(not 0 <= j < self.n for j in selected) or len(set(selected)) != len(
            selected
        ):
            raise ValueError("indices")
        m = copy.deepcopy(self.net)
        opt = torch.optim.AdamW(m.parameters(), lr=0.0007)
        w = torch.zeros(SLOTS)
        if len(selected):
            w[list(selected)] = 1 / len(selected)
        curve = []
        for k in range(40):
            z = m(self.x[k])
            ce = F.cross_entropy(m(self.v), self.t, reduction="none")
            penalty = ((z - self.teacher[k]) ** 2).mean(1)
            loss = (
                F.cross_entropy(z, self.y[k])
                + w @ ce
                + 0.1 * (penalty * self.good[k]).sum() / self.good[k].sum().clamp_min(1)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            curve.append(loss.item())
        return m, curve
