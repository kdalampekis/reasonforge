import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from vision_train import ROOT, SEEDS, dataset, model

from reasonforge.core import digest
from reasonforge.discovery.search import explain
from reasonforge.memory import atomic, lock
from reasonforge.training import checkpoint


@torch.no_grad()
def embed(net, x):
    return torch.cat(
        [
            net(z.contiguous(memory_format=torch.channels_last) if z.ndim == 4 else z)
            for z in x.split(128)
        ]
    )


def clusters(h, y):
    a = h.reshape(len(h), 64, 16).mean(2).numpy().astype(float)
    c = np.zeros(len(y), int)
    for label in np.unique(y):
        ids = np.flatnonzero(y == label)
        z = a[ids]
        left = z[np.argmax(((z - z.mean(0)) ** 2).sum(1))]
        right = z[np.argmax(((z - left) ** 2).sum(1))]
        for _ in range(20):
            j = ((z - left) ** 2).sum(1) > ((z - right) ** 2).sum(1)
            if j.all() or not j.any():
                break
            left, right = z[~j].mean(0), z[j].mean(0)
        c[ids] = j
    return c


def risk(y, c, sensitive, wrong):
    group = 4 * y + 2 * c + sensitive.astype(int)
    return (1 + np.bincount(group, weights=wrong)[group] - wrong) / (
        1 + np.bincount(group)[group]
    )


def samples(y, weights=None):
    a = np.ones(len(y)) if weights is None else weights.astype(float)
    return a / np.bincount(y, weights=a)[y] / len(np.unique(y))


def measure(net, image, y, h, seed):
    # No metadata or group identities in this function.
    n = len(y)
    masks = np.arange(16)
    labels = []
    grid = torch.arange(32)
    quad = (grid[:, None] >= 16).long() * 2 + (grid >= 16).long()
    for i in masks:
        z = image.clone()
        z[:, :, (int(i) >> quad) & 1 == 1] = 128 / 255
        labels.append(embed(net, z).argmax(1).numpy())
    codes = np.stack(labels, 1)
    minimal = []
    keep = []
    for row in codes:
        k, m = explain(masks, row != row[0], 4)
        keep.append(k)
        minimal.append(sum(1 << t for t in m))
    rng = np.random.default_rng(seed)
    donor = np.zeros(n, int)
    for cls in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == cls))
        donor[ids] = np.roll(ids, 1)
    assert (donor != np.arange(n)).all() and (y[donor] == y).all()
    dist = (
        ((grid[:, None] - 15.5) ** 2 + (grid - 15.5) ** 2)
        .flatten()
        .argsort(stable=True)
    )
    swapped = []
    logits = embed(net[-1], h)
    for region in (dist[-256:], dist[:256]):
        z = image.clone().contiguous().view(n, 3, -1)
        z[:, :, region] = z[donor][:, :, region]
        swapped.append(embed(net, z.view(n, 3, 32, 32)))
    q = logits.softmax(1)
    outer, inner = [(s.softmax(1) - q).abs().sum(1).numpy() / 2 for s in swapped]
    count = np.array([v.bit_count() for v in minimal])
    c = clusters(h, y)
    wrong = codes[:, 0] != y
    assert (codes[:, 0] == logits.argmax(1).numpy()).all()
    single = (codes[:, [1, 2, 4, 8]] != codes[:, 0, None]).any(1)
    rate = risk(y, c, single, wrong)
    loss = nn.functional.cross_entropy(
        logits, torch.tensor(y), reduction="none"
    ).numpy()
    return {
        "codes": codes,
        "minimal": minimal,
        "keep": keep,
        "count": count,
        "cluster": c,
        "risk": rate,
        "outer": outer,
        "inner": inner,
        "donor": donor,
        "loss": loss,
        "wrong": wrong,
        "swap": torch.stack(swapped).argmax(2).numpy(),
    }


def arms(y, d):
    result = {
        "natural": None,
        "class": samples(y),
        "cluster": samples(2 * y + d["cluster"]),
        "risk": samples(y, d["risk"]),
    }
    rng = np.random.default_rng(42)
    for key in ["loss", "count", "outer"]:
        high = np.zeros(len(y))
        for k in np.unique(y):
            ids = np.flatnonzero(y == k)
            high[
                ids[
                    np.lexsort((rng.random(len(ids)), -d[key][ids]))[
                        : max(1, len(ids) // 4)
                    ]
                ]
            ] = 1
        result[key] = samples(y, high)
    return result


def refit(head, h, y, tr, rep, p, seed, pt=None):
    rng = np.random.default_rng(seed)
    m = copy.deepcopy(head)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0003)
    curve = []
    for _ in range(160):
        idx = np.r_[rng.choice(tr, 32, p=pt), rng.choice(rep, 32, p=p)]
        loss = nn.functional.cross_entropy(m(h[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(loss.item())
    return m, curve


def trial(task, seed, x, y, split, groups, out):
    tick = time.monotonic()
    tr, rep, dev = split
    root = ROOT / f"{task}_{seed}"
    file = root / "base.pt"
    parent = json.loads((root / "base.json").read_text())["sha"]
    assert digest(file.read_bytes()) == parent
    net = model(task)
    net.load_state_dict(torch.load(file, weights_only=True))
    net.eval()
    h = embed(net[:-1], x)
    yr = y[rep].numpy()
    d = measure(net, x[rep], yr, h[rep], seed)
    methods = arms(yr, d)
    heads: dict = {"parent": (net[-1], [])}
    for key, p in methods.items():
        heads[key] = refit(net[-1], h, y, tr, rep, p, seed)
    guard = copy.deepcopy(net[-1])
    with torch.no_grad():
        for a, b in zip(guard.parameters(), heads["risk"][0].parameters()):
            a.lerp_(b, 0.25)
    heads["guard"] = (guard, [])
    # Only the privileged control may consult place metadata before scoring.
    if task == "waterbirds":
        heads["oracle"] = refit(
            net[-1],
            h,
            y,
            tr,
            rep,
            samples(2 * yr + groups[rep]),
            seed,
            samples(2 * y[tr].numpy() + groups[tr]),
        )
    labels = y[dev].numpy()
    group = 2 * labels + groups[dev] if task == "waterbirds" else labels
    base = embed(net[-1], h[dev]).argmax(1).numpy()
    rows = []
    preds = {}
    for key, (head, curve) in heads.items():
        checkpoint(head, out / f"{key}.pt")
        pred = embed(head, h[dev]).argmax(1).numpy()
        preds[key] = pred
        correct = pred == labels
        acc = [float(correct[group == k].mean()) for k in np.unique(group)]
        recall = [float(correct[labels == k].mean()) for k in np.unique(labels)]
        rows.append(
            {
                "method": key,
                "accuracy": float(correct.mean()),
                "balanced": float(np.mean(recall)),
                "worst": min(acc),
                "groups": acc,
                "lost": int((~correct & (base == labels)).sum()),
                "curve": curve,
            }
        )
    # Evaluate overlap with rare class-background pairs only after all heads exist.
    assoc = {}
    if task == "waterbirds":
        minority = yr != groups[rep]
        assoc = {
            k: float((np.ones(len(rep)) / len(rep) if p is None else p) @ minority)
            for k, p in methods.items()
        }
        assoc["cluster_agreement"] = float(
            np.mean(
                [
                    max(
                        (d["cluster"][yr == c] == groups[rep][yr == c]).mean(),
                        (d["cluster"][yr == c] != groups[rep][yr == c]).mean(),
                    )
                    for c in (0, 1)
                ]
            )
        )
    np.savez_compressed(out / "probes.npz", **d, rep=rep, dev=dev)
    np.savez_compressed(out / "pred.npz", **preds)
    atomic(
        out / "done.json",
        {
            "parent": parent,
            "task": task,
            "seed": seed,
            "rows": rows,
            "assoc": assoc,
            "seconds": time.monotonic() - tick,
        },
    )
    print(task, seed, rows[0]["accuracy"], time.monotonic() - tick, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/probes_v6")
    with lock(root):
        for task in sys.argv[1:]:
            x, y, split, groups = dataset(task)
            for seed in SEEDS:
                out = root / f"{task}_{seed}"
                out.mkdir(exist_ok=True)
                if (out / "done.json").exists():
                    continue
                while not (ROOT / out.name / "base.json").exists():
                    time.sleep(3)
                trial(task, seed, x, y, split, groups, out)
