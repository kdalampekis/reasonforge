from fractions import Fraction as Q

import numpy as np
import torch
from torch.nn import functional as F

from learning.formal import reasons
from reasonforge.probability.circuits import (
    bayes_network,
    compile_sdd,
    restrict,
    weighted_model_count,
)

ARMS = [
    "continue",
    "augment",
    "static",
    "replay",
    "prob",
    "margin",
    "gradient",
    "semantic",
    "separation",
    "maximum",
    "single",
    "fresh",
    "frozen",
    "shuffled",
    "contrast",
    "periodic",
    "session",
    "restart",
    "loss",
    "constrained",
    "rules",
    "formal",
]
MENU = ["continue", "replay", "prob", "semantic", "fresh"]
SELECT = ["loss", "constrained", "rules", "formal"]


def lookup():
    weights = []
    for i in range(16):
        ok = np.arange(4)
        event = ((i >> ok) & 1).astype(bool)
        sr, nr = reasons(event, 0)
        # Mask fixes matching literals at code zero.
        support = [(ok & s) == 0 for s in sr]
        ct = np.isin(ok, nr)
        mass = []
        for p in [Q(1, 4), Q(3, 4)]:
            model = bayes_network([((), [p]), ((), [p])])
            risk = 1 - weighted_model_count(compile_sdd(event), [(1 - p, p)] * 2)
            ref = restrict(model, ~event)
            assert risk == (ref[1] if ref else 0)
            mass.append(float(risk))
        weights.append([support[0], np.sum(support, 0), ct, np.full(4, max(mass))])
    return torch.tensor(np.array(weights), dtype=torch.float32)


LUT = lookup()


def code(p):
    return (p == p[..., :1]).long() @ torch.tensor([1, 2, 4, 8])


def rank(arm, x, w, seed):
    z = x @ w
    p = z.softmax(-1)
    prob = p.max(-1).values
    c = code(z.argmax(-1))
    uncert = (1 - prob).mean((1, 2))
    if arm == "margin":
        return -p.topk(2).values.diff(dim=-1).abs().mean((1, 2, 3))
    if arm == "gradient":
        return ((p * (1 - p)).sum(-1).sqrt() * x.norm(dim=-1)).mean((1, 2))
    if arm in [
        "prob",
        "semantic",
        "maximum",
        "separation",
        "periodic",
        "session",
        "restart",
    ]:
        return uncert
    if arm in ["continue", "augment"]:
        return torch.rand(len(x), generator=torch.Generator().manual_seed(seed))
    if arm in ["fresh", "single", "frozen", "contrast", "shuffled"]:
        s = LUT[c, 3, 0].mean(1) + uncert * 0.1
        if arm == "shuffled":
            s = s[torch.randperm(len(s), generator=torch.Generator().manual_seed(seed))]
        return s
    return (c != 15).float().mean(1) + uncert * 0.1


def proposal(kind, w, mom, x, y, base, nat, labels, seed, t):
    # x is source by environment by code by feature
    start = base if kind in ["frozen", "static"] else w
    pred = x @ start
    p = pred.argmax(-1)
    target = y[:, None, None].expand_as(p)
    bad = p != target
    wt = torch.ones_like(p, dtype=torch.float)
    gen = torch.Generator().manual_seed(seed)
    if kind in ["static", "replay"]:
        wt += 3 * bad
    if kind == "prob":
        wt += 3 * (1 - pred.softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1))
    if kind == "margin":
        wt += 3 / (1 + pred.topk(2).values.diff(dim=-1).squeeze(-1).abs())
    if kind == "gradient":
        wt += (pred.softmax(-1) - F.one_hot(target, pred.size(-1))).norm(
            dim=-1
        ) * x.norm(dim=-1)
    if kind == "augment":
        wt = F.one_hot(torch.randint(4, p.shape[:2], generator=gen), 4).float()
    if kind in ["single", "fresh", "frozen", "shuffled", "contrast"]:
        idx = code(p)
        groups = LUT[idx, {"single": 0, "contrast": 2}.get(kind, 1)]
        # Bad anchors target the sufficient support, good anchors emphasize escapes.
        bonus = torch.where(
            bad[:, :, :1], groups, groups.amax(-1, keepdim=True) - groups
        )
        if kind == "contrast":
            bonus = groups
        if kind == "shuffled":
            bonus = bonus[torch.randperm(len(bonus), generator=gen)]
        wt += 2 * bonus
    semantic = kind in [
        "semantic",
        "separation",
        "maximum",
        "single",
        "fresh",
        "frozen",
        "shuffled",
        "contrast",
        "session",
        "restart",
    ] or (kind == "periodic" and t % 2 == 1)
    h = w.clone()
    v = mom.clone() if kind != "restart" else torch.zeros_like(mom)
    for _ in range(4):
        h.requires_grad_()
        obj = F.cross_entropy(nat @ h, labels)
        if kind != "continue":
            z = x @ h
            ce = F.cross_entropy(
                z.flatten(0, 2), target.flatten(), reduction="none"
            ).reshape_as(wt)
            term = (ce * wt).sum() / wt.sum()
            if semantic:
                term = (
                    term
                    + (z.softmax(-1) - z[:, :, :1].softmax(-1)).square().sum(-1).mean()
                )
            if kind == "separation":
                term = (
                    term
                    + F.relu(
                        1
                        - z.gather(-1, target.unsqueeze(-1)).squeeze(-1)
                        + z.masked_fill(
                            F.one_hot(target, z.size(-1)).bool(), -torch.inf
                        ).amax(-1)
                    ).mean()
                )
            if kind == "maximum":
                term = term + ce.amax((1, 2)).mean()
            obj = (obj + term) / 2
        v = 0.8 * v + torch.autograd.grad(obj, h)[0]
        h = h.detach() - 0.035 * v
    return h, v


def scores(x, y, w, h):
    z = x @ h
    a = (x @ w).argmax(-1)
    b = z.argmax(-1)
    good = a == y[:, None, None]
    right = b == y[:, None, None]
    ce = F.cross_entropy(z.flatten(0, 2), y.repeat_interleave(8)).item()
    corr = float((~good & right).sum() - 2 * (good & ~right).sum()) - 0.1 * ce
    rules = corr + float(right.all(2).sum()) - float((code(b) != 15).sum())
    # Sufficient terms for each anchor via LUT, evaluate preserved and refuted supports.
    support = LUT[code(a), 1]
    new = LUT[code(b), 1]
    keep = (((support == 0) | right).all(2) & good[:, :, 0]).sum()
    invalid = ((~good[:, :, 0]) & ((support > 0) & right).any(2)).sum()
    build = (right[:, :, 0] & ((new > 0) & ~good).any(2)).sum()
    return [-ce, corr, rules, rules + float(keep + invalid + build)]
