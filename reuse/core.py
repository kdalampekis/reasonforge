import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from emergence.study import EPOCHS, I, Net, T, X, design, reason
from emergence.study import ROOT as OLD

OUT = Path("reuse")
ROOT = Path("artifacts/reuse")


def save(name, rows):
    with (OUT / (name + ".csv")).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def risk(h, p, y, v):
    w = np.zeros(64)
    w[v + 32 * y[v]] = 1
    w[v + 32 * (1 - y[v])] = 9
    result = {}
    for name, weights in [("uniform", np.ones(64)), ("shift", w), ("test", w > 0)]:
        costs = []
        for z in h:
            a = np.array(
                [
                    np.bincount(z, weights=weights * (y == i), minlength=256)
                    for i in range(2)
                ]
            )
            costs.append(a.min(0).sum() / weights.sum())
        err = weights[p != y].sum() / weights.sum()
        assert 0 <= costs[0] <= costs[1] <= err
        result.update({name: err, name + "1": costs[0], name + "2": costs[1]})
    return result


def historical():
    rows = []
    with (Path("emergence") / "metrics.csv").open() as f:
        old = {
            (int(r["seed"]), int(r["t"])): r
            for r in csv.DictReader(f)
            if r["domain"] == "full" and r["layer"] == "0"
        }
    for law in range(1, 5):
        for k in range(24):
            seed, y, _, v = design(law, k)
            log = json.loads((OLD / str(seed) / "audit.json").read_text())
            for t in EPOCHS:
                b = log[str(t)]
                z = risk(np.array(b["h"][1:]), np.array(b["q"][0]), y, v)
                assert np.allclose(
                    [z["uniform"], z["shift"]],
                    [float(old[seed, t][n]) for n in ["error", "risk"]],
                )
                rows.append(dict(seed=seed, t=t, **z))
    save("historical", rows)


def data(study, law, k):
    seed = 80000 + 1000 * study + 100 * law + k
    u = np.random.default_rng(seed).permutation(32)
    v = u[24:]
    u = u[:24]
    y = design(law, 0)[1]
    if study >= 20:
        a, b, c, d, e, _ = X.T
        y = [b, a ^ b, (a & c) | (b & e), (a & d) | (b & c) | (c & e)][law - 1]
    tr = u + 32 * (y[u] ^ (np.arange(24) < 2 * (k % 4)))
    assert np.array_equal(y, y[I ^ 32])
    return seed, y, tr, v


def forward(m, x):
    hidden = []
    soft = []
    for l in m.layers[:2]:
        z = l(x)
        s = z.tanh()
        x = 2 * (z > 0).double() - 1 + (s - s.detach())
        hidden.append(x)
        soft.append(s)
    return hidden, soft, m.layers[2](x).flatten()


def codes(h):
    return [
        (z.detach().numpy() > 0).astype(int) @ (1 << np.arange(z.shape[1])) for z in h
    ]


def target_layer(h, y):
    c = []
    for z in codes(h):
        c.append(
            np.minimum(*[np.bincount(z[y == i], minlength=128) for i in range(2)]).sum()
        )
    return int(c[1] - c[0] >= c[0])


def relations(y, u, seed):
    diff = y[u, None] != y[u]
    rng = np.random.default_rng(seed)
    perm = np.arange(len(u))
    for i in [0, 1]:
        ix = np.flatnonzero(y[u] == i)
        perm[ix] = rng.permutation(ix)
    masks = {}
    for name in ["first", "complete"]:
        inside = []
        for x in u:
            terms = reason(y, x, u)[0]
            if name == "first":
                terms = terms[:1]
            inside.append((((x ^ u)[:, None] & terms) == 0).any(1))
        a = np.array(inside)
        masks[name] = ~(a | a.T)
    masks["shuffled"] = masks["complete"][perm[:, None], perm]
    masks["sep"] = diff
    masks["class"] = diff
    return {k: torch.from_numpy(z) for k, z in masks.items()}


def expand(m, j, mode, x, seed):
    h, _, logits = forward(m, x)
    z = codes(h)[j]
    p = np.zeros(64, dtype=int)
    p[z] = logits.detach().numpy() > 0
    assert np.array_equal(p[z], logits.detach().numpy() > 0)
    D = np.unique(z)
    count = np.zeros(6)
    for a in D:
        count += X[reason(p, a, D)[0]].sum(0)
    idx = (
        int(np.argmax(count))
        if mode == "guided"
        else int(np.random.default_rng(seed).integers(6))
    )
    torch.manual_seed(seed + 100000)
    a = m.layers[j]
    b = m.layers[j + 1]
    l = nn.Linear(6, 7, dtype=torch.double)
    r = nn.Linear(7, b.out_features, dtype=torch.double)
    with torch.no_grad():
        l.weight[:6].copy_(a.weight)
        l.bias[:6].copy_(a.bias)
        r.weight[:, :6].copy_(b.weight)
        r.bias.copy_(b.bias)
        if mode != "fresh":
            l.weight[6].mul_(0.1).add_(a.weight[idx])
            l.bias[6].copy_(a.bias[idx])
            r.weight[:, idx].mul_(0.5)
            r.weight[:, 6].copy_(r.weight[:, idx])
    m.layers[j] = l
    m.layers[j + 1] = r
    return idx if mode != "fresh" else -1


def train(seed, y, tr, mode, path):
    torch.manual_seed(seed)
    m = Net()
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    u = np.r_[tr, tr ^ 32]
    Y = torch.tensor(y[u], dtype=torch.double)
    masks = relations(y, u, seed)
    layer = unit = -1
    trace = []
    schedule, _, variant = mode.partition("_")
    for t in range(60):
        if t == 20:
            torch.save(m.state_dict(), path / "20.pt")
            if mode in ["guided", "fresh", "random"]:
                layer = target_layer(forward(m, T[u])[0], y[u])
                unit = expand(m, layer, mode, T[u], seed)
                opt = torch.optim.Adam(m.parameters(), lr=0.03)
        paired = mode != "ordinary"
        reg = mode
        if variant:
            paired = {
                "early": t < 10,
                "middle": 25 <= t < 35,
                "late": t >= 50,
                "periodic": t % 6 == 0,
            }[schedule]
            reg = variant
        opt.zero_grad()
        h, s, z = forward(m, T[u])
        n = 48 if paired else 24
        loss = nn.functional.binary_cross_entropy_with_logits(z[:n], Y[:n])
        if paired and reg in masks:
            if t % 10 == 0 or variant:
                layer = target_layer(h, y[u])
            a = s[layer]
            dist = torch.cdist(a, a, compute_mode="donot_use_mm_for_euclid_dist")
            sep = (1 - dist[masks[reg]]).relu().square()
            inv = (
                (a[:24] - a[24:]).square().mean()
                if reg != "class"
                else dist[~masks[reg]].square().mean() / 6
            )
            loss = loss + 0.25 * (sep.sum() / max(1, len(sep)) + inv)
        assert torch.isfinite(loss)
        trace.append([float(loss.detach()), layer, int(paired)])
        loss.backward()
        opt.step()
    torch.save(m.state_dict(), path / "60.pt")
    (path / "trace.json").write_text(json.dumps(trace))
    return m, layer, unit
