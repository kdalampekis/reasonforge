import copy
import time
from pathlib import Path

import numpy as np
import torch
from acquire import fit
from torch.nn import functional as F
from value_study import deep

from reasonforge.core import bits
from reasonforge.data import truth, world
from reasonforge.discovery.search import edits, explain
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize

ROOT = Path("artifacts/mechanism_v8")
SEEDS = tuple(range(101, 121))
ARCHS = ("original", "deep")


def inputs(seed):
    rng = np.random.default_rng(seed)
    raw = bits(14)
    perm = rng.permutation(14)
    x = raw[:, perm]
    y = truth(raw)
    codes = np.stack([raw[:, i : i + 3].sum(1) >= 2 for i in (8, 11)], 1)
    split = world("D0").split[np.arange(len(raw)) % 256]
    prob = np.prod(np.where(codes == y[:, None], 0.97, 0.03), axis=1) * (
        split == "train"
    )
    tr = rng.choice(len(y), 4096, p=prob / prob.sum())
    return x, y, codes, split, tr, perm


def local(j, p, masks, decode):
    ids = decode ^ j
    bad = p[ids] != p[j]
    _, minimal = explain(masks, bad, 14)
    return ids, bad, np.isin(masks, minimal)


def pairs(anchors, p, masks, decode, seed):
    rng = np.random.default_rng(seed + 1453)
    sizes = np.array([int(m).bit_count() for m in masks])
    selected: list[list[int]] = []
    overlap = []
    for j in anchors:
        ids, bad, small = local(int(j), p, masks, decode)
        valid = bad & (ids % 256 == j % 256)
        candidates = [
            (int(a), int(b))
            for a in np.flatnonzero(valid & small)
            for b in np.flatnonzero(valid & ~small & (sizes == sizes[a]))
        ]
        if candidates:
            overlap.append(int(j))
        if len(selected) >= 8 or any(t[0] % 256 == j % 256 for t in selected):
            continue
        rng.shuffle(candidates)
        for a, b in candidates:
            u, v = int(masks[a]), int(masks[b])
            if all(
                u != s and v != t and (u ^ s).bit_count() == (v ^ t).bit_count()
                for _, _, _, s, t in selected
            ):
                selected.append([int(j), int(ids[a]), int(ids[b]), u, v])
                break
    return selected, overlap


def proposals(centers, p, masks, decode, seed):
    order = np.random.default_rng(seed + 510)
    control = np.random.default_rng(seed + 710)
    sizes = np.array([int(m).bit_count() for m in masks])
    rows = []
    pool: list[int] = []
    for j in centers:
        ids, bad, small = local(int(j), p, masks, decode)
        valid = ids % 256 == j % 256
        options = order.permutation(np.flatnonzero(small))
        ref = 0.0
        m = 0.0
        chosen = matched = None
        if len(options):
            chosen = int(ids[options[0]])
            matched = int(
                ids[control.choice(np.flatnonzero(bad & (sizes == sizes[options[0]])))]
            )
            m = float(valid[small].mean())
            for k in np.unique(sizes[small]):
                ref += float(
                    (sizes[small] == k).mean() * valid[bad & (sizes == k)].mean()
                )
        pool.extend(int(ids[i]) for i in options[:4] if valid[i])
        rows.append(
            {
                "source": int(j),
                "minimal": chosen,
                "matched": matched,
                "expected": m,
                "reference": ref,
                "trials": [int(ids[i]) for i in options[:4]],
            }
        )
    return rows, pool


def penalties(z, teacher):
    delta = z - teacher
    return {
        "preserve": delta.square().mean(),
        "center": delta.mean(1).square().mean(),
        "margin": ((delta[:, 1] - delta[:, 0]) / 2).square().mean(),
    }


def branch(net, X, Y, tr, old, ids, seed, objective):
    m = copy.deepcopy(net)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0007)
    rng = np.random.default_rng(seed + 1)
    curve = []
    for _ in range(40):
        b = rng.choice(tr, 128)
        logits = m(X[b])
        loss = F.cross_entropy(logits, Y[b])
        if ids:
            loss = loss + F.cross_entropy(m(X[ids]), Y[ids])
            if objective != "mean":
                good = old[b] == Y[b].numpy()
                teacher = net(X[b[good]]).detach()
                loss = loss + 0.1 * penalties(logits[good], teacher)[objective]
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(loss.item())
    return m, curve


def study(seed, folder):
    tick = time.monotonic()
    x, y, codes, split, tr, perm = inputs(seed)
    X = torch.Tensor(x)
    Y = torch.tensor(y)
    nets = {"original": network(14, seed), "deep": deep(seed)}
    old = {}
    data: dict = {}
    good = (split == "repair") & (codes == y[:, None]).all(1)
    for name, net in nets.items():
        path = folder / name
        path.mkdir(exist_ok=True)
        curve = fit(net, X, Y, tr, [], seed, 300)
        checkpoint(net, path / "parent.pt")
        old[name] = exact(x, quantize(net)).argmax(1)
        good &= old[name] == y
        data[name] = {"curve": curve}
    ids = np.random.default_rng(seed + 310).permutation(np.flatnonzero(good))
    centers = ids[np.sort(np.unique(ids % 256, return_index=True)[1])[:16]]
    assert len(centers) == 16
    masks = edits(14, 3)
    decode = bits(14)[masks][:, np.argsort(perm)] @ (1 << np.arange(14))
    np.savez_compressed(
        folder / "inputs.npz", train=tr, perm=perm, centers=centers, eligible=ids
    )
    for name, net in nets.items():
        p = old[name]
        rows, pool = proposals(centers, p, masks, decode, seed)
        matched, overlap = pairs(ids, p, masks, decode, seed)
        sets = {
            "continued": [],
            "pool": pool,
            "minimal": [r[1] for r in matched],
            "nonminimal": [r[2] for r in matched],
        }
        trials = []
        for key, examples in sets.items():
            assert all(split[i] == "repair" and p[i] != y[i] for i in examples)
            objectives = {
                "continued": ["mean"],
                "pool": ["mean", "preserve", "margin", "center"],
            }.get(key, ["mean", "preserve"])
            for objective in objectives:
                m, trace = branch(net, X, Y, tr, p, examples, seed, objective)
                label = key + "_" + objective
                checkpoint(m, folder / name / (label + ".pt"))
                if key == "minimal" and objective == "mean":
                    other, _ = branch(net, X, Y, tr, p, list(examples), seed, objective)
                    assert all(
                        torch.equal(v, other.state_dict()[k])
                        for k, v in m.state_dict().items()
                    )
                trials.append({"label": label, "examples": examples, "curve": trace})
        data[name].update(
            {"proposals": rows, "pairs": matched, "overlap": overlap, "trials": trials}
        )
    data["seconds"] = time.monotonic() - tick
    atomic(folder / "done.json", data)
    print(seed, [len(data[k]["pairs"]) for k in ARCHS], data["seconds"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with lock(ROOT):
        for seed in SEEDS:
            folder = ROOT / str(seed)
            folder.mkdir(exist_ok=True)
            if not (folder / "done.json").exists():
                study(seed, folder)
