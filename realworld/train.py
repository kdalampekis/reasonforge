import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from realworld.base import PAIRS, SEEDS, dataset
from realworld.data import O, R
from realworld.feedback import ARMS, MENU, SELECT, proposal, rank, scores


def group(w, mom, d, g, q, arm):
    h = w.clone()
    v = mom.clone()
    for _ in range(4):
        h.requires_grad_()
        loss = F.cross_entropy(d.x[d.keep] @ h, d.y[d.keep], reduction="none")
        means = torch.stack([loss[g == i].mean() for i in range(4)])
        if arm == "dro":
            q = (q.log() + 0.3 * means.detach()).softmax(0)
        v = 0.8 * v + torch.autograd.grad(means @ q, h)[0]
        h = h.detach() - 0.035 * v
    return h, v, q


def fit(t, a, d, val, seed, regime, arm):
    root = R / f"{t}-{a}"
    base = torch.load(root / f"{seed}.pt", weights_only=True)
    w = base
    mom = torch.zeros_like(w)
    gen = torch.Generator().manual_seed(seed)
    order = torch.randperm(384, generator=gen) + 128
    remaining = order.clone()
    q = torch.full((4,), 0.25)
    heads = [w]
    records = []
    if arm in ["dro", "balanced"]:
        with np.load(R / f"{t}-dev/train.npz") as f:
            g = torch.tensor(f["g"])[d.keep]
    for j in range(1, 6):
        start = time.perf_counter()
        key = seed * 10 + j
        if regime == "A":
            ix = order[(j - 1) * 64 : j * 64]
        else:
            s = rank(
                arm,
                d.v[remaining, :, :4],
                base if arm in ["static", "frozen"] else w,
                key,
            )
            ix = remaining[s.argsort(descending=True, stable=True)[:64]]
            remaining = remaining[~torch.isin(remaining, ix)]
        used = order[:320] if arm == "session" else ix
        anchor = d.keep[torch.randint(len(d.keep), (128,), generator=gen)]
        choices = MENU if arm in SELECT else [arm]
        options = []
        values = []
        for kind in choices:
            if arm in ["dro", "balanced"]:
                h, v, q = group(w, mom, d, g, q, arm)
            else:
                h, v = proposal(
                    kind,
                    w,
                    mom,
                    d.v[used, :, :4],
                    d.labels[used],
                    base,
                    d.x[anchor],
                    d.y[anchor],
                    key,
                    j,
                )
            options.append((h, v))
            if arm in SELECT:
                values.append(scores(val.v[:64, :, :4], val.labels[:64], w, h))
        idx = int(np.argmax(np.array(values)[:, SELECT.index(arm)])) if values else 0
        w, mom = options[idx]
        assert torch.isfinite(w).all()
        heads.append(w)
        records.append(
            {
                "index": ix.tolist(),
                "scores": values,
                "choice": choices[idx],
                "seconds": time.perf_counter() - start,
            }
        )
    return torch.stack(heads), records


def main():
    for t, a in PAIRS:
        result = json.loads((O / f"{t}-{a}.json").read_text())
        assert np.mean([x["acc"] for x in result["runs"]]) > result["majority"]
        d, val = dataset(t, a)
        for seed in SEEDS:
            path = R / f"{t}-{a}" / f"branches-{seed}.pt"
            if path.exists():
                continue
            data = {}
            for regime in ["A", "B"] if a == "resnet" else ["A"]:
                for arm in ARMS + (
                    ["balanced", "dro"] if t == "waterbirds" and regime == "A" else []
                ):
                    if regime == "B" and arm == "session":
                        continue
                    data[regime + "-" + arm] = fit(t, a, d, val, seed, regime, arm)
            torch.save(data, path)
        print(t, a, flush=True)


if __name__ == "__main__":
    main()
