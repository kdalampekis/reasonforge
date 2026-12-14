import json
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from realworld.data import TASKS, O, R

SEEDS = list(range(19001, 19013))
PAIRS = [
    (t, a)
    for t in TASKS
    for a in (["resnet", "compact"] if t in TASKS[:2] else ["resnet"])
]


def raw(task, arch, split):
    d = R / f"{task}-{'test' if split == 'test' else 'dev'}"
    with np.load(d / f"{split}.npz") as f, np.load(d / f"{split}-{arch}.npz") as a:
        return SimpleNamespace(
            x=torch.from_numpy(a["base"]),
            v=torch.from_numpy(a["z"]),
            y=torch.tensor(f["y"]).long(),
            panel=torch.tensor(f["panel"]),
            clean=f["clean"],
            ix=f["ix"],
        )


def standard(d, mu):
    def norm(x):
        z = F.normalize(x - mu, dim=-1) * 4
        return torch.cat([z, torch.ones_like(z[..., :1])], -1)

    d.x = norm(d.x)
    d.v = norm(d.v)
    d.labels = d.y[d.panel]
    return d


def dataset(t, a):
    d = raw(t, a, "train")
    keep = torch.ones(len(d.x), dtype=torch.bool)
    keep[d.panel[128:]] = False
    mu = d.x[keep].mean(0)
    d = standard(d, mu)
    d.keep = torch.where(keep)[0]
    d.mu = mu
    return d, standard(raw(t, a, "val"), mu)


def measure(z, y):
    prob = z.softmax(-1)
    conf, p = prob.max(-1)
    correct = p == y
    bins = torch.floor(conf * 10).clamp(max=9)
    ece = sum(
        abs(((correct.float() - conf) * (bins == i)).mean().item()) for i in range(10)
    )
    table = (
        torch.bincount(y * z.shape[-1] + p, minlength=z.shape[-1] ** 2)
        .reshape(z.shape[-1], -1)
        .float()
    )
    return {
        "acc": correct.float().mean().item(),
        "balanced": (table.diag() / table.sum(1).clamp(min=1)).mean().item(),
        "f1": (2 * table.diag() / (table.sum(1) + table.sum(0)).clamp(min=1))
        .mean()
        .item(),
        "ece": ece,
    }


def baseline(t, a, d, v):
    directory = R / f"{t}-{a}"
    directory.mkdir()
    rows = []
    for seed in SEEDS:
        start = time.perf_counter()
        torch.manual_seed(seed)
        w = (torch.randn(d.x.shape[1], int(d.y.max()) + 1) * 0.01).requires_grad_()
        opt = torch.optim.SGD([w], lr=0.22, momentum=0.9, weight_decay=0.001)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 400, eta_min=0.02)
        for j in range(400):
            i = d.keep[torch.randint(len(d.keep), (128,))]
            x, y = d.x[i], d.y[i]
            if t != "waterbirds":
                k = torch.randint(128, (32,))
                label = d.labels[k]
                x = torch.cat([x, d.v[k, label % 2, 3]])
                y = torch.cat([y, label])
            opt.zero_grad()
            loss = F.cross_entropy(x @ w, y)
            loss.backward()
            opt.step()
            sch.step()
        w = w.detach()
        torch.save(w, directory / f"{seed}.pt")
        s = measure(v.x @ w, v.y)
        s.update(
            seed=seed,
            time=time.perf_counter() - start,
            shift=float(
                ((v.v[:, :, 3] @ w).argmax(-1) == v.labels[:, None]).float().mean()
            ),
        )
        assert torch.isfinite(w).all()
        rows.append(s)
    majority = float(v.y.bincount().max() / len(v.y))
    out = {
        "majority": majority,
        "runs": rows,
        "labels": len(d.keep),
        "features": len(w) - 1,
    }
    (O / f"{t}-{a}.json").write_text(json.dumps(out, indent=1))
    print(
        t,
        a,
        majority,
        {
            k: round(np.mean([r[k] for r in rows]), 4)
            for k in ["acc", "balanced", "shift", "ece"]
        },
        flush=True,
    )


if __name__ == "__main__":
    for t, a in PAIRS:
        baseline(t, a, *dataset(t, a))
