import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from torch import nn

from learning.formal import minimal

ROOT = Path("artifacts/lr07")
OUT = Path("emergence")
I = np.arange(64)
X = (I[:, None] >> np.arange(6)) & 1
T = torch.tensor(2 * X - 1, dtype=torch.double)
EPOCHS = [0, 1, 5, 10, 20, 60]


def save(name, data):
    with (OUT / (name + ".csv")).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def design(law, k):
    a, b, c, d, e, _ = X.T
    y = [a, a | b, (a & b) | (c & d), (a & b) | (a & c) | (d & e)][law - 1]
    seed = 71000 + 100 * law + k
    perm = np.random.default_rng(seed).permutation(32)
    u, v = perm[:24], perm[24:]
    tr = u + 32 * (y[u] ^ (np.arange(24) < 2 * (k % 4)))
    assert np.array_equal(y, y[I ^ 32])
    return seed, y, tr, v


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(6, n, dtype=torch.double) for n in [6, 6, 1]]
        )

    def forward(self, x, start=0):
        for layer in self.layers[start:2]:
            z = layer(x)
            soft = z.tanh()
            x = (2 * (z > 0).double() - 1) + (soft - soft.detach())
        return self.layers[2](x).flatten()


@torch.no_grad()
def tables(m):
    h = [I]
    for layer in m.layers[:2]:
        h.append((layer(T[h[-1]]) > 0).numpy().astype(int) @ (1 << np.arange(6)))
    q = [(m(T, j) > 0).numpy().astype(int) for j in range(3)]
    for j in range(3):
        assert np.array_equal(q[j][h[j]], q[0])
    return h, q


def fit(seed, y, tr, d):
    torch.manual_seed(seed)
    m = Net()
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    for t in range(61):
        if t in EPOCHS:
            torch.save(m.state_dict(), d / f"{t}.pt")
        if t == 60:
            break
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            m(T[tr]), torch.tensor(y[tr], dtype=torch.double)
        )
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()


def reason(p, x, domain):
    flip = domain[p[domain] != p[x]] ^ x
    terms = minimal(((I[:, None] & flip) != 0).all(1))
    clauses = minimal(np.isin(I, flip))
    cover = ((I[:, None] & terms) == 0).any(1)
    assert np.array_equal(
        cover, ((I[:, None] & np.asarray(clauses, dtype=int)) != clauses).all(1)
    )
    assert not cover[flip].any()
    return terms, clauses, cover


def floor(h, y):
    return (
        np.minimum(*[np.bincount(h[y == j], minlength=64) for j in [0, 1]]).sum() / 64
    )


def summarize(p, states, dom):
    book = {}
    rows = []
    for anchor in np.unique(states):
        x = int(anchor)
        s, n, c = reason(p, x, dom)
        book[x] = [s, n]
        union = int(np.bitwise_or.reduce(s))
        first = ((dom ^ x) & s[0]) == 0
        overlap = [
            (a & b).bit_count() / (a | b).bit_count() for a in s for b in s if a < b
        ]
        rows.append(
            [
                len(s),
                len(s) > 1,
                len(n),
                np.mean([a.bit_count() for a in s]),
                np.mean(c[dom ^ x] & ~first),
                np.mean(overlap) if overlap else np.nan,
                bool(union & 32),
            ]
        )
    arr = np.asarray(rows)
    r = dict(
        zip(
            ["terms", "multi", "clauses", "size", "extra", "overlap", "bit5"],
            arr.mean(0),
            strict=True,
        )
    )
    r["overlap"] = np.nanmean(arr[:, 5]) if np.isfinite(arr[:, 5]).any() else ""
    return book, r


def patches(key, h, p, tr, book, rng):
    out = []
    for a in tr:
        x, b = int(h[a]), int(h[a ^ 32])
        terms = book[x][0]
        u = int(np.bitwise_or.reduce(terms))

        def random_mask(n, rng=rng):
            return int(sum(1 << i for i in rng.choice(6, n, replace=False)))

        diff = np.argsort(-np.abs(X[x] - X[b]), kind="stable")
        for mode, z in [
            ("first", terms[0]),
            ("randomFirst", random_mask(terms[0].bit_count())),
            ("union", u),
            ("random", random_mask(u.bit_count())),
            ("largest", sum(1 << i for i in diff[: u.bit_count()])),
            ("whole", 63),
            ("ablate", u),
        ] + [(f"unit{j}", 1 << j) for j in range(6)]:
            dest = (x & ~z) | ((0 if mode == "ablate" else b) & z)
            ids = np.flatnonzero(h == dest)
            out.append(
                dict(
                    **key,
                    a=a,
                    mode=mode,
                    mask=z,
                    state=dest,
                    witness=ids[0] if len(ids) else -1,
                    same=int(dest in [x, b]),
                    discord=int(p[x] != p[b]),
                    flip=int(p[x] != p[dest]),
                )
            )
    return out


def audit(law, k, events, stats):
    seed, y, tr, v = design(law, k)
    d = ROOT / str(seed)
    d.mkdir()
    fit(seed, y, tr, d)
    m = Net()
    log = {}
    for t in EPOCHS:
        m.load_state_dict(torch.load(d / f"{t}.pt", weights_only=True))
        hs, qs = tables(m)
        pred = qs[0]
        err = pred != y
        risk = 0.9 * err[v + 32 * (1 - y[v])].mean() + 0.1 * err[v + 32 * y[v]].mean()
        log[t] = {"h": [z.tolist() for z in hs], "q": [z.tolist() for z in qs]}
        for j, (h, p) in enumerate(zip(hs, qs, strict=True)):
            key = {"seed": seed, "law": law, "k": k, "t": t, "layer": j}
            dep = h != h[I ^ 32]
            signal = np.logical_or.reduce(
                [(h != h[I ^ (1 << b)]) & (y != y[I ^ (1 << b)]) for b in range(5)]
            )
            for name, dom in [
                ("observed", np.unique(h[tr])),
                ("reachable", np.unique(h)),
                ("full", I),
            ]:
                book, r = summarize(p, h[tr], dom)
                log[t][str(j) + name] = book
                stats.append(
                    dict(
                        **key,
                        domain=name,
                        states=len(dom),
                        train=1 - err[tr].mean(),
                        risk=risk,
                        warning=(pred[tr] != pred[tr ^ 32]).mean(),
                        sensitive=dep.mean(),
                        mixed=(dep & signal).mean(),
                        collision=floor(h, y),
                        error=err.mean(),
                        **r,
                    )
                )
                if t == 60 and j and name == "reachable":
                    events.extend(
                        patches(
                            key, h, p, tr, book, np.random.default_rng(seed * 10 + j)
                        )
                    )
    (d / "audit.json").write_text(json.dumps(log))


def gate(stats):
    results = []
    for start in [0, 12]:

        def field(t, name, start=start):
            return np.array(
                [
                    float(r[name])
                    for r in stats
                    if int(r["layer"]) == 0
                    and r["domain"] == "full"
                    and int(r["t"]) == t
                    and start <= int(r["k"]) < start + 12
                ]
            ).reshape(4, 12)

        def rank(a):
            return rankdata(a, axis=1) - 6.5

        y = rank(field(60, "risk"))

        def corr(x, y=y, axis=None):
            return (x * y).sum(axis) / np.maximum(
                1, np.sqrt((x * x).sum(axis) * (y * y).sum(axis))
            )

        x = rank(field(10, "warning"))
        a = corr(x)
        b = corr(rank(field(10, "train")))
        individual = corr(x, axis=1)
        results.append(
            {
                "start": start,
                "warning": a,
                "train": b,
                "laws": individual.tolist(),
                "passed": bool(
                    a >= 0.5 and a - b >= 0.1 and (individual > 0).sum() >= 3
                ),
            }
        )
    return results


if __name__ == "__main__":
    ROOT.mkdir()
    start = time.perf_counter()
    stats: list[dict] = []
    events: list[dict] = []
    for law in range(1, 5):
        for k in range(24):
            audit(law, k, events, stats)
        print(law, time.perf_counter() - start, flush=True)
    save("metrics", stats)
    save("patches", events)
    save("gate", gate(stats))
