import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reasonforge.core import Table, bits, digest, environment
from reasonforge.counterexamples import oracle
from reasonforge.data import World, world
from reasonforge.explain import greedy
from reasonforge.lab.patches import integer_scores
from reasonforge.memory import atomic, lock
from reasonforge.p3.domain import groups
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize


def admissions() -> World:
    X = bits(10)
    base = world("D0")
    y = (X[:, :3].sum(1) >= 2).astype(int)
    return World(
        X, y, base.source[:1024], base.split[:1024], (8, 9), X[:, 8] + 2 * X[:, 9]
    )


def run(task: str, seed: int, out: Path) -> dict:
    tick = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tab = task == "admissions"
    d = admissions() if tab else world("D1")
    g = groups(d)
    X = torch.Tensor(d.X)
    y = d.X[:, 2] if task == "marker" else d.y
    Y = torch.tensor(y)
    if tab:
        src = rng.choice(np.flatnonzero(d.split[:256] == "train"), 2048)
        a = y[src] ^ (rng.random(len(src)) > 0.95)
        proxy = a ^ (rng.random(len(src)) > 0.95)
        train = src + 256 * a + 512 * proxy
        parent = network(10, seed)
    else:
        train = d.draw("train", 2048, 0.98 if task == "planted" else -1, seed)
        X = X.reshape(-1, 1, 8, 8)
        parent = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(512, 2)
        )
    assert np.all(d.split[train] == "train")
    opt = torch.optim.AdamW(parent.parameters(), lr=0.003)
    curve = []

    def step(loss, optimizer):
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        curve.append(loss.item())

    for _ in range(6):
        for batch in rng.permutation(train).reshape(-1, 64):
            step(F.cross_entropy(parent(X[batch]), Y[batch]), opt)

    def predict(model):
        if tab:
            return exact(d.X, quantize(model)).argmax(1)
        return np.concatenate([integer_scores(model, b) for b in X.split(256)]).argmax(
            1
        )

    old = predict(parent)
    dev = g[d.split[g[:, 0]] == "dev"]
    repair = g[d.split[g[:, 0]] == "repair"]
    rows = []
    for arm in (
        ["parent", "continued"] if task == "marker" else ["parent", "continued", "pair"]
    ):
        net = copy.deepcopy(parent)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        rng = np.random.default_rng(seed + 345)
        start = len(curve)
        if arm != "parent":
            for _ in range(32):
                batch = rng.choice(train, 64)
                twin = g[d.source[batch], rng.integers(g.shape[1], size=64)]
                z = net(X[batch])
                loss = F.cross_entropy(z, Y[batch])
                if arm == "pair":
                    loss = loss + F.mse_loss(z, net(X[twin]))
                step(loss, opt)
        path = out / f"{arm}.pt"
        checkpoint(net, path)
        p = predict(net)
        table = Table(d.X, p)
        witnesses = []
        edges = []
        for k in range(2 if tab else 6):
            u = np.arange(g.shape[1])
            left = u[(u & (1 << k)) == 0]
            right = left ^ (1 << k)
            edges.append(int((p[g[:, left]] != p[g[:, right]]).sum()))
            for i, j in zip(repair[:, left].flatten(), repair[:, right].flatten()):
                if p[i] == p[j] or y[i] != y[j]:
                    continue
                for h in (i, j):
                    truth = (
                        int(sum(int(v) for v in d.X[h, :3]) > 1)
                        if tab
                        else oracle(d.X[h])
                    )
                    assert truth == y[h]
                assert d.source[i] == d.source[j] and np.sum(d.X[i] != d.X[j]) == 1
                witnesses.append(
                    [int(i), int(j), greedy(table, int(i)), greedy(table, int(j))]
                )
                break
        acc = p[dev] == y[dev]
        rows.append(
            {
                "method": arm,
                "sha": digest(path.read_bytes()),
                "edges": edges,
                "witnesses": witnesses,
                "accuracy": float(acc.mean()),
                "robust": float(acc.all(1).mean()),
                "group_accuracy": acc.reshape(len(dev), 2, 2).mean((0, 1)).tolist()
                if tab
                else [],
                "drift": float((old != p).mean()),
                "lost": int(((old == y) & (p != y)).sum()),
                "gain": int(((old != y) & (p == y)).sum()),
                "curve": curve[:start] if arm == "parent" else curve[start:],
            }
        )
        np.save(out / f"{arm}.npy", p)
    np.save(out / "train.npy", train)
    return {
        "task": task,
        "seed": seed,
        "environment": environment(),
        "seconds": time.perf_counter() - tick,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/transfer_v3")
    with lock(root):
        for task in ("admissions", "planted", "independent", "marker"):
            for seed in (11, 23, 37, 53, 71):
                path = root / f"{task}_{seed}"
                if (path / "done.json").exists():
                    continue
                path.mkdir(exist_ok=True)
                result = run(task, seed, path)
                atomic(path / "done.json", result)
                print(task, seed, [r["accuracy"] for r in result["rows"]], flush=True)
