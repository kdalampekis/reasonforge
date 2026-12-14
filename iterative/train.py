"""Five inherited repair cycles. No evaluation inputs in this program."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

from transfer.engine import bits, families, net, replay
from transfer.independent import generate, lookup

ROOT = Path("artifacts/lr03")
ARMS = ["fresh", "static", "reason", "shuffle", "random", "continue", "scratch"]
SEEDS = range(6117, 6125)


def domain(seed, t):
    tags, a, b, _ = generate(seed, t)
    q = (tags[:4, None] * 256 + np.arange(256)).ravel()
    x = np.arange(64) // 16 * 256 + a % 256
    y = np.repeat(b.reshape(4, 16), 16, axis=0).ravel()
    assert np.array_equal(q[x], a) and np.array_equal(lookup(q), y)
    return q, x, y


def choose(x, y, p, f, seed, r, arm):
    g = np.random.default_rng([seed, r])
    sh = np.random.default_rng([seed, r, 99])
    menus = x[:, None] ^ (16 * np.arange(1, 16))
    assert np.all(y[menus] == y[x, None])
    errors = p[menus] != y[menus]
    order = g.random(menus.shape)
    for j, (sr, nr) in enumerate(f):
        if arm not in ("shuffle", "reason") or not errors[j].any():
            continue
        ok = p[x[j]] == y[x[j]]
        masks = np.asarray(nr if ok else sr, dtype=int)
        edits = (menus[j] ^ x[j])[:, None]
        hit = (edits & masks) == (masks if ok else 0)
        scores = hit.sum(1)[errors[j]]
        order[j, errors[j]] += sh.permutation(scores) if arm == "shuffle" else scores
    if arm != "random":
        order[errors] += 512
    chosen = menus[np.arange(len(x)), order.argmax(1)]
    if arm != "random":
        assert np.array_equal(p[chosen] != y[chosen], errors.any(1))
    return chosen


def update(m, X, Y, x, c, n, lr):
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    losses = []
    for _ in range(n):
        opt.zero_grad()
        z = m(X).flatten()
        loss = (bce(z[x], Y[x]) + bce(z[c], Y[c])) / 2
        assert torch.isfinite(loss)
        losses.append(loss.item())
        loss.backward()
        opt.step()
    return losses


def fit(d, seed, t, a):
    d.mkdir()
    torch.manual_seed(seed)
    q, x, y = domain(seed, t)
    X = bits(q, 16)
    Y = torch.tensor(y, dtype=torch.double)
    m = net(16, a)
    torch.save(m.state_dict(), d / "init.pt")
    logs = {}
    logs["parent"] = update(m, X, Y, x, x, 120, 0.01)
    torch.save(m.state_dict(), d / "parent.pt")
    stream: list[np.ndarray] = []
    for arm in ARMS:
        name = "init" if arm == "scratch" else "parent"
        m.load_state_dict(torch.load(d / f"{name}.pt", weights_only=True))
        for r in range(6):
            key = f"{arm}{r}"
            start = time.process_time()
            z, _ = replay(m, X)
            mid = time.process_time()
            f = families(z, x)
            end = time.process_time()
            p = z > 0
            if r == 5 or arm == "continue":
                c = x
            elif arm == "scratch":
                c = stream[r]
            elif arm == "static":
                c = stream[0]
            else:
                c = choose(x, y, p, f, seed, r, arm)
                if arm == "fresh":
                    stream.append(c)
            select = time.process_time()
            losses = update(m, X, Y, x, c, 30, 0.003) if r < 5 else []
            finish = time.process_time()
            if r < 5:
                torch.save(m.state_dict(), d / f"{arm}{r + 1}.pt")
            logs[key] = {
                "z": z.tolist(),
                "family": f,
                "batch": c.tolist() if r < 5 else [],
                "loss": losses,
                "query": mid - start,
                "explain": end - mid,
                "select": select - end,
                "train": finish - select,
            }
    (d / "history.json").write_text(json.dumps(logs))


if __name__ == "__main__":
    ROOT.mkdir()
    start = time.process_time()
    for seed in SEEDS:
        for t in range(4):
            for a in range(2):
                fit(ROOT / f"{seed}-{t}-{a}", seed, t, a)
        print(seed, time.process_time() - start, flush=True)
    (ROOT / "complete").touch()
