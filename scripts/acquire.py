import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from reasonforge.core import bits, digest, environment
from reasonforge.data import truth, world
from reasonforge.discovery.search import edits, explain, order
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize


def fit(net, x, y, train, examples, seed, steps):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002 if steps > 40 else 0.0007)
    curve = []
    for _ in range(steps):
        idx = rng.choice(train, 128)
        if examples:
            idx[:32] = rng.choice(examples, 32)
        loss = F.cross_entropy(net(x[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(loss.item())
    return curve


def trial(out, seed, task, filtered=False):
    rng = np.random.default_rng(seed)
    raw = bits(14)
    perm = rng.permutation(14)
    x = raw[:, perm]
    src = np.arange(len(x)) % 256
    part = world("D0").split[src]
    y = truth(raw) if task != "marker" else raw[:, 8]
    codes = np.stack([raw[:, i : i + 3].sum(1) for i in (8, 11)], 1)
    codes = codes % 2 if task == "parity" else (codes >= 2).astype(int)
    align = (codes == y[:, None]).all(1) if task != "marker" else np.ones(len(y), bool)
    shift = (codes != y[:, None]).all(1) if task != "marker" else align
    prob = (
        np.prod(np.where(codes == y[:, None], 0.97, 0.03), axis=1)
        if task != "marker"
        else np.ones(len(y))
    )
    prob *= part == "train"
    train = rng.choice(len(x), 4096, p=prob / prob.sum())
    X, Y = torch.Tensor(x), torch.tensor(y)
    net = network(14, seed)
    curve = fit(net, X, Y, train, [], seed, 300)
    checkpoint(net, out / "parent.pt")
    if filtered:
        base = Path("artifacts/acquire_v4") / out.name
        assert (
            digest((base / "parent.pt").read_bytes())
            == json.loads((base / "done.json").read_text())["parent"]
        )
        original = torch.load(base / "parent.pt", weights_only=True)
        assert all(torch.equal(original[k], v) for k, v in net.state_dict().items())
    layers = quantize(net)
    logits = exact(x, layers)
    old = logits.argmax(1)
    pool = rng.permutation(np.flatnonzero((part == "repair") & align & (old == y)))
    centers = pool[np.sort(np.unique(src[pool], return_index=True)[1])[:24]]
    assert len(centers) >= 16
    masks = edits(14, 3)
    decode = bits(14)[:, np.argsort(perm)] @ (1 << np.arange(14))
    ball = centers[:, None] ^ decode[masks]
    valid = (src[ball] == src[centers, None]) & (y[ball] == y[centers, None])
    assert np.all((x[ball] ^ x[centers, None]) == bits(14)[masks])
    iid = (part == "dev") & align
    dev = (part == "dev") & shift
    anchors = np.unique(train[old[train] == y[train]])[:32]
    rules = []
    for i in anchors:
        ids = i ^ decode[masks]
        keep, _ = explain(masks, old[ids] != old[i], 14)
        region = ids[(masks & keep) == 0]
        if np.all(y[region] == y[i]):
            rules.append(region)
    np.savez_compressed(
        out / "inputs.npz", perm=perm, centers=centers, train=train, old=old, ball=ball
    )
    rows = []
    for arm in (
        "random",
        "uncertainty",
        "occlusion",
        "failure",
        "adaptive",
        "formal",
        "hybrid",
        *(("flip_random", "blind_flip") if filtered else ("oracle",)),
    ):
        start = time.perf_counter()
        ranks, proof = order(
            ("flip_random" if arm == "blind_flip" else arm),
            masks,
            logits[ball],
            14,
            seed,
            valid if arm == "oracle" else None,
        )
        events = []
        observed: list[int] = []
        for i in range(16):
            ranking = ranks[i]
            if arm == "adaptive" and observed:
                ranking = sorted(
                    ranking,
                    key=lambda j: (
                        -(
                            observed.count(j)
                            if old[ball[i, j]] != old[centers[i]]
                            else 0
                        )
                    ),
                )
            k = next(
                j for j in ranking if not filtered or arm == "blind_flip" or valid[i, j]
            )
            a = int(centers[i])
            b = int(ball[i, k])
            ok = bool(valid[i, k])
            hit = ok and old[b] != old[a]
            if hit:
                assert part[b] == "repair" and (a & 255) == (b & 255)
                assert int(exact(x[[b]], layers).argmax(1)[0]) != int(y[b])
                observed.append(k)
            events.append([a, b, int(masks[k]), ok, bool(hit)])
        search = time.perf_counter() - start
        atomic(out / f"{arm}.json", {"events": events, "proof": proof})
        for budget in (4, 16):
            batch = events[:budget]
            examples = [e[1] for e in batch if e[-1]]
            child = copy.deepcopy(net)
            start = time.perf_counter()
            trace = fit(child, X, Y, train, examples, seed + 1, 40)
            elapsed = time.perf_counter() - start
            path = out / f"{arm}_{budget}.pt"
            checkpoint(child, path)
            p = exact(x, quantize(child)).argmax(1)
            np.save(path.with_suffix(".npy"), p)
            rows.append(
                {
                    "method": arm,
                    "budget": budget,
                    "valid": sum(e[3] for e in batch),
                    "hits": len(examples),
                    "first": next((i + 1 for i, e in enumerate(batch) if e[-1]), None),
                    "supports": len({e[2] for e in batch if e[-1]}),
                    "search": search,
                    "seconds": elapsed,
                    "accuracy": float((p[dev] == y[dev]).mean()),
                    "delta": float(
                        (p[dev] == y[dev]).mean() - (old[dev] == y[dev]).mean()
                    ),
                    "iid": float((p[iid] == y[iid]).mean()),
                    "lost": int(((p != y) & (old == y) & (part == "dev")).sum()),
                    "kept": sum(bool(np.all(p[g] == old[g])) for g in rules),
                    "rules": len(rules),
                    "sha": digest(path.read_bytes()),
                    "curve": trace,
                }
            )
    return {
        "seed": seed,
        "task": task,
        "environment": environment(),
        "parent": digest((out / "parent.pt").read_bytes()),
        "curve": curve,
        "centers": len(centers),
        "iid": float((old[iid] == y[iid]).mean()),
        "shift": float((old[dev] == y[dev]).mean()),
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--filtered", action="store_true")
    filtered = parser.parse_args().filtered
    root = Path("artifacts/filtered_v4" if filtered else "artifacts/acquire_v4")
    with lock(root):
        for task in ("majority", "parity", "marker"):
            for seed in (11, 23, 37, 53, 71):
                out = root / f"{task}_{seed}"
                if (out / "done.json").exists():
                    continue
                out.mkdir(exist_ok=True)
                result = trial(out, seed, task, filtered)
                atomic(out / "done.json", result)
                print(
                    task,
                    seed,
                    result["iid"],
                    result["shift"],
                    [r["hits"] for r in result["rows"] if r["budget"] == 16],
                    flush=True,
                )
