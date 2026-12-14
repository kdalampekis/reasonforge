"""Finite-domain acquisition and validated region objectives."""

import numpy as np
import torch

from transfer.engine import families
from transfer.verify import check_families

GROUP = [
    "mean",
    "maximum",
    "lse",
    "variance",
    "worst",
    "tail",
    "relation",
    "interaction",
    "hinge",
]
OPERATORS = ["project", "null", "rank", "head", "hidden", "contrast"]
POINT = [
    "fresh",
    "random",
    "hard",
    "fallback",
    "soft",
    "prob",
    "mixed",
    "two",
    "complete",
    "necessary",
    "curriculum",
]
STUDENT = ["labels", "kd", "property", "hybrid"]
CYCLES = ["frozen", "adaptive", "continuous", "reset"]


def evidence(x, y, z):
    f = families(z, x)
    p = z > 0
    check_families(f, x, p)
    groups = []
    for i, (sr, _) in zip(x, f, strict=True):
        for k in sr:
            j = i ^ np.arange(256)[np.arange(256) & k == 0]
            if np.all(y[j] == p[i]):
                groups.append(j)
    return f, groups


def regroup(groups, y, seed):
    rng = np.random.default_rng(seed)
    bins: dict = {}
    alt = groups.copy()
    for i, g in enumerate(groups):
        bins.setdefault((y[g[0]], len(g)), []).append(i)
    for (_, n), idx in bins.items():
        a = rng.permutation(np.concatenate([groups[i] for i in idx])).reshape(-1, n)
        for i, g in zip(idx, a, strict=True):
            alt[i] = g
    return alt


def matrix(groups):
    if not groups:
        return None
    sizes = np.array(list(map(len, groups)))
    idx = np.zeros((len(groups), sizes.max()), dtype=int)
    for i, j in enumerate(groups):
        idx[i, : len(j)] = j
    return (
        torch.tensor(idx),
        torch.tensor(np.arange(sizes.max()) < sizes[:, None]),
        torch.tensor(sizes),
    )


def penalty(kind, B, z, Y, b):
    if B is None:
        return z.sum() * 0
    i, m, n = B
    v = b[i]
    mean = (v * m).sum(1) / n
    if kind == "mean":
        return mean.mean()
    if kind == "maximum":
        return v.masked_fill(~m, -torch.inf).amax(1).mean()
    if kind == "lse":
        return (
            (2 * v).masked_fill(~m, -torch.inf).logsumexp(1) - n.double().log()
        ).mean() / 2
    if kind == "variance":
        return mean.var(unbiased=False)
    if kind == "worst":
        return mean.amax()
    if kind == "tail":
        return mean.topk((len(mean) + 3) // 4).values.mean()
    if kind == "relation":
        prob = z[i].sigmoid()
        return (
            (((prob - (prob * m).sum(1, keepdim=True) / n[:, None]) ** 2 * m).sum(1))
            / n
        ).mean()
    if kind == "interaction":
        return (mean**2).mean()
    assert kind == "hinge"
    return (1 - (2 * Y[i] - 1) * z[i]).relu().masked_fill(~m, -torch.inf).amax(1).mean()


def pick(arm, x, y, p, f, seed, r=0, old=None):
    u = np.random.default_rng([seed, r]).random((64, 15))
    choices = []
    for j, (sr, nr) in enumerate(f):
        edits = 16 * np.arange(1, 16)
        menu = x[j] ^ edits
        err = p[menu] != y[menu]
        minimal = np.isin(edits, nr)
        if arm in ("hard", "fallback", "mixed", "soft", "prob"):
            minimal &= np.bitwise_count(edits) == 1

        def exit_mask(terms, edits=edits):
            return ((edits[:, None] & np.asarray(terms)) != 0).all(1)

        score = u[j].copy()
        if arm == "hard" and not (minimal & err).any():
            choices.append(x[j])
            continue
        if arm in [
            "hard",
            "fallback",
            "mixed",
            "soft",
            "prob",
            "necessary",
            "curriculum",
        ]:
            if arm == "prob":
                freq = (
                    np.bincount(
                        (x[j // 16 * 16 : j // 16 * 16 + 16] >> 4) & 15, minlength=16
                    )
                    + 1
                )
                score = -np.log(1 - score) / (-freq[(menu >> 4) & 15] * (1 + minimal))
            elif arm == "necessary":
                score += np.where(minimal, 5 - np.bitwise_count(edits).astype(float), 0)
            elif arm == "curriculum":
                score += np.bitwise_count(edits).astype(float) * (-1 if r == 0 else 1)
                score += 5 * minimal
            elif arm != "mixed" or j % 2 == 0:
                score += minimal * (0.5 if arm == "soft" else 1)
        elif arm in ("two", "complete"):
            score += exit_mask(sr[:2] if arm == "two" else sr)
        elif arm == "adaptive" and old is not None:
            score += 2 * old[menu] + minimal
        if arm != "random" and err.any():
            score[~err] = -np.inf
        choices.append(menu[score.argmax()])
    c = np.array(choices)
    assert np.all(y[c] == y[x])
    return c
