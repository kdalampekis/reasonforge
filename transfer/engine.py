import copy
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector as vec

from learning.formal import reasons
from learning.pilot import data, shortcut, truth
from transfer.diagnostics import bits_gained, diversity, geometry
from transfer.signals import make


def bits(q, width):
    return torch.tensor(
        ((q[:, None] >> np.arange(width)) & 1).astype(float), dtype=torch.double
    )


def net(width, arch):
    return (
        nn.Sequential(
            nn.Linear(width, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        if not arch
        else nn.Sequential(nn.Linear(width, 24), nn.Tanh(), nn.Linear(24, 1))
    ).double()


def forward(m, x):
    h = m[:-1](x)
    return m[-1](h).flatten(), h


def replay(m, X):
    with torch.no_grad():
        z, h = forward(m, X)
        y = X.numpy()
        for layer in m:
            if isinstance(layer, nn.Linear):
                y = y @ layer.weight.numpy(force=True).T + layer.bias.numpy(force=True)
            elif isinstance(layer, nn.ReLU):
                y = y.clip(min=0)
            else:
                y = np.tanh(y)
        assert torch.isfinite(z).all() and np.array_equal(y.ravel() > 0, z.numpy() > 0)
        return z.numpy(), h.numpy()


def families(z, x):
    return [
        reasons(z[i // 256 * 256 : i // 256 * 256 + 256] > 0, int(i) % 256) for i in x
    ]


def tensorize(groups):
    if not groups:
        return None
    return torch.tensor(np.concatenate(groups)), torch.repeat_interleave(
        torch.arange(len(groups)), torch.tensor(list(map(len, groups)))
    )


def robust(v, index):
    if index is None:
        return v.sum() * 0
    ids, group = index
    return (
        v.new_zeros(int(group[-1]) + 1)
        .scatter_reduce(0, group, v[ids], reduce="amax", include_self=False)
        .mean()
    )


def lossfn(m, X, Y, x, weights, idx, links, kind):
    z, h = forward(m, X)
    b = F.binary_cross_entropy_with_logits(z, Y, reduction="none")
    out = b[x].mean()
    if kind == "continue":
        return out
    corr = b[idx].mean() if idx is not None else b @ weights
    out = (out + corr) / 2
    if kind in ("rel", "combo", "hidden", "targeted", "margin", "contrast"):
        pos, neg = idx[:, ::2], idx[:, 1::2]
        assert (
            torch.equal(Y[pos], Y[x, None].expand_as(Y[pos]))
            and (Y[neg] != Y[x, None]).all()
        )
        if kind in ("rel", "combo"):
            out = out + 0.5 * (z[pos].sigmoid() - z[x, None].sigmoid()).square().mean()
        if kind == "margin":
            out = (
                out + 0.2 * F.relu(1 - (2 * Y[neg] - 1) * (z[neg] - z[x, None])).mean()
            )
        if kind in ("hidden", "targeted"):
            out = out + 0.1 * (h[pos] - h[x, None]).square().mean()
        if kind == "contrast":
            u = F.normalize(h)
            out = (
                out
                + 0.1
                * F.softplus(((u[neg] - u[pos]) * u[x, None]).sum(-1) / 0.2).mean()
            )
    if kind in ("legit", "defect", "joint", "combo", "direct"):
        hinge = F.relu(1 - (2 * Y - 1) * z)
        if kind in ("legit", "joint", "combo"):
            out = out + 0.2 * robust(hinge, links[0])
        if kind in ("defect", "joint"):
            out = out + 0.2 * robust(hinge, links[1])
        if kind == "direct":
            out = out + 0.2 * robust(hinge, links[2])
    return out


def arms(sets, weights):
    plans = {k: (k, "points") for k in sets}
    plans.update({k: (k, "weight") for k in weights})
    for k in [
        "rel",
        "hidden",
        "margin",
        "contrast",
        "targeted",
        "legit",
        "defect",
        "joint",
        "combo",
        "direct",
    ]:
        plans[k] = ("interact", k)
        if k in ("rel", "hidden", "margin", "contrast"):
            plans[k + "Random"] = ("random", k)
    return {"continue": ("oracle", "continue"), "oracle": ("oracle", "weight"), **plans}


def shuffle_bins(bins, y, seed):
    g = np.random.default_rng(seed)
    alt = [a.copy() for a in bins]
    for c in (0, 1):
        idx = [i for i, b in enumerate(bins) if y[b[0]] == c]
        if not idx:
            continue
        src = np.concatenate([bins[i] for i in idx])
        assert (y[src] == c).all()
        new = g.permutation(src)
        start = 0
        for i in idx:
            alt[i] = new[start : start + len(bins[i])]
            start += len(bins[i])
        assert start == len(new)
    return alt


def fitjob(d, seed, t, arch, inputs, width, selected=None):
    d.mkdir()
    torch.manual_seed(seed)
    tags, train, labels, g = inputs
    nt = len(train) // 16
    train_tags = tags[:nt]
    ids = np.concatenate([tag * 256 + np.arange(256) for tag in train_tags])
    X = bits(ids, width)
    x = np.arange(len(train)) // 16 * 256 + train % 256
    assert np.array_equal(ids[x], train)
    assert np.array_equal(train % 16, np.arange(len(train)) % 16)
    y = labels[ids % 16 + 16 * (np.arange(len(ids)) // 256)]
    assert np.array_equal(y[x], labels)
    Y = torch.tensor(y, dtype=torch.double)
    p = net(width, arch)
    opt = torch.optim.Adam(p.parameters(), lr=0.01)
    logs: dict = {"parent": []}
    for _ in range(120):
        opt.zero_grad()
        l = F.binary_cross_entropy_with_logits(p(X[x]).flatten(), Y[x])
        logs["parent"].append(l.item())
        l.backward()
        opt.step()
    torch.save(p.state_dict(), d / "parent.pt")
    start = time.perf_counter()
    z, _ = replay(p, X)
    f = families(z, x)
    gradX = X[x].requires_grad_()
    grad = torch.autograd.grad(p(gradX).sum(), gradX)[0].numpy()
    mid = time.perf_counter()
    sets, w, groups, stats, obligations = make(x, y, z, f, grad, g, nt)
    links = list(map(tensorize, groups))
    plans = arms(sets, w)
    altlinks = links
    if selected and "shuffle" in selected:
        alt = shuffle_bins(groups[0], y, seed * 100 + 2 * t + arch)
        altlinks = [tensorize(alt), *links[1:]]
        plans["shuffle"] = ("interact", "legit")
        (d / "shuffle_bins.json").write_text(json.dumps([a.tolist() for a in alt]))
    prepared = time.perf_counter()
    (d / "evidence.json").write_text(
        json.dumps(
            {
                "family": f,
                "terms": obligations,
                "coverage": {k: v.tolist() for k, v in stats.items()},
                "extract_s": mid - start,
                "plan_s": prepared - mid,
            }
        )
    )
    np.savez(
        d / "inputs.npz", ids=ids, x=x, train=train, y=y, tags=tags, z=z, **sets, **w
    )
    w["oracle"] = np.full(len(y), 1 / len(y))
    changes: dict = {}
    vectors: dict = {}
    for name, (policy, kind) in plans.items():
        if selected is not None and name not in selected:
            continue
        m = copy.deepcopy(p)
        start = time.perf_counter()
        if kind == "targeted":
            m[-1].requires_grad_(False)
        opt = torch.optim.Adam(m.parameters(), lr=0.003)
        idx = sets.get(policy)
        wt = torch.tensor(w.get(policy, []))
        logs[name] = []
        for i in range(30):
            opt.zero_grad()
            loss = lossfn(
                m, X, Y, x, wt, idx, altlinks if name == "shuffle" else links, kind
            )
            loss.backward()
            if i == 0:
                vectors[name + "Grad"] = vec(
                    [
                        v.grad if v.grad is not None else torch.zeros_like(v)
                        for v in m.parameters()
                    ]
                ).detach()
            opt.step()
            logs[name].append(loss.item())
        vectors[name + "Update"] = (vec(m.parameters()) - vec(p.parameters())).detach()
        elapsed = time.perf_counter() - start
        new, _ = replay(m, X)
        torch.save(m.state_dict(), d / (name + ".pt"))
        post = families(new, x)
        (d / (name + ".json")).write_text(json.dumps(post))
        correct = (new > 0) == y
        support = (
            idx.ravel()
            if idx is not None
            else x
            if name == "continue"
            else np.flatnonzero(w[policy])
        )
        changes[name] = {
            "seconds": elapsed,
            "unique": len(set(support)),
            "point_bits": bits_gained(x, support),
            "orbit_bits": bits_gained(x, support, np.arange(len(y)) & ~240),
            "train_change": float(np.mean((z > 0) != (new > 0))),
            "preserved": sum(bool(correct[a].all()) for a in groups[0]),
            "legitimate": len(groups[0]),
            "fixed": sum(bool(correct[a].all()) for a in groups[1]),
            "invalid": len(groups[1]),
            "train_acc": float(correct[x].mean()),
            "policy": policy,
            "kind": kind,
        }
        if idx is not None and idx.shape == sets["random"].shape:
            changes[name]["vs_random"] = diversity(idx.ravel(), sets["random"].ravel())
    names = list(changes)
    for name in names:
        for other in names:
            if name >= other:
                continue
            for suffix in ("Grad", "Update"):
                changes[name][other + suffix] = geometry(
                    vectors[name + suffix], vectors[other + suffix]
                )
    np.savez(d / "vectors.npz", **{k: v.numpy() for k, v in vectors.items()})
    (d / "changes.json").write_text(json.dumps(changes))
    (d / "logs.json").write_text(json.dumps(logs))


def evaluate(d, t, arch, width, test_tags, label_fn):
    ids = np.concatenate([v * 256 + np.arange(256) for v in test_tags])
    with np.load(d / "inputs.npz") as a:
        assert not set(ids >> 8) & set(a["ids"] >> 8)
        assert np.array_equal(label_fn(a["ids"]), a["y"])
    X = bits(ids, width)
    y = label_fn(ids)
    s = shortcut(t, ids)
    aligned = s == y
    size = len(ids) // 16
    index = np.arange(len(ids)).reshape(size, 16)
    # Each set of 16 nuisance states at fixed core and tag
    index = index.reshape(-1, 16, 16).transpose(0, 2, 1).reshape(-1, 16)
    match = aligned[index]

    def law(rate):
        return np.where(
            match,
            rate / match.sum(1, keepdims=True),
            (1 - rate) / (~match).sum(1, keepdims=True),
        )

    outputs = {"ids": ids, "labels": y}
    scores = {}
    for name in json.loads((d / "logs.json").read_text()):
        m = net(width, arch)
        m.load_state_dict(torch.load(d / (name + ".pt"), weights_only=True))
        z, h = replay(m, X)
        outputs[name] = z
        pred = z > 0
        acc = pred == y
        vary = np.ptp(pred[index].astype(int), axis=1) > 0
        if name == "parent":
            initial = pred
            old = vary
        variance = h[index].var(1).mean()
        scores[name] = [
            float(v)
            for v in [
                acc.mean(),
                (acc[index] * law(0.94)).sum() / size,
                (acc[index] * law(0.06)).sum() / size,
                min(acc[(s == i) & (y == j)].mean() for i in (0, 1) for j in (0, 1)),
                ((initial == y) & ~acc).mean(),
                (initial != pred).mean(),
                vary.mean(),
                (vary & ~old).mean(),
                variance,
                variance / max(1e-15, h.var(0).mean()),
            ]
        ]
    np.savez(d / "eval.npz", **outputs)
    (d / "scores.json").write_text(json.dumps(scores))


def run(root, seeds, width, generate, label_fn, selected=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root.mkdir()
    jobs = []
    for seed in seeds:
        for t in range(4):
            for arch in range(2):
                d = root / f"{seed}-{t}-{arch}"
                inputs = generate(seed, t)
                fitjob(d, seed, t, arch, inputs, width, selected)
                jobs.append(
                    (d, t, arch, width, inputs[0][len(inputs[1]) // 16 + 2 :], label_fn)
                )
        print("fitted", seed, time.process_time(), flush=True)
    for job in jobs:
        evaluate(*job)
    print(
        "done", time.process_time(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), range(5201, 5207), 11, data, truth)
