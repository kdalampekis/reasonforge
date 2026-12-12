import copy
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from acquire import fit

from reasonforge.core import bits, digest
from reasonforge.data import truth, world
from reasonforge.discovery.search import edits
from reasonforge.integration.factors import select, signals
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize


def run(seed, out):
    base = Path(f"artifacts/acquire_v4/majority_{seed}")
    a = np.load(base / "inputs.npz")
    parent = network(14, seed)
    sha = digest((base / "parent.pt").read_bytes())
    assert sha == json.loads((base / "done.json").read_text())["parent"]
    parent.load_state_dict(torch.load(base / "parent.pt", weights_only=True))
    raw = bits(14)
    x = raw[:, a["perm"]]
    y = truth(raw)
    split = world("D0").split[np.arange(len(y)) % 256]
    z = exact(x, quantize(parent))
    old = z.argmax(1)
    train = a["train"]
    ball = a["ball"][:16]
    centers = ball[:, 0]
    assert (
        np.all(split[train] == "train")
        and np.all(split[centers] == "repair")
        and np.all(old[centers] == y[centers])
    )
    valid = (ball % 256) == (centers[:, None] % 256)
    flip = old[ball] != old[centers, None]
    masks = edits(14, 3)
    start = time.perf_counter()
    info = signals(masks, z[ball], x, train, ball)
    shared = time.perf_counter() - start
    codes = np.stack([raw[:, i : i + 3].sum(1) >= 2 for i in (8, 11)], 1)
    dev = split == "dev"
    shift = dev & (codes != y[:, None]).all(1)
    aligned = dev & (codes == y[:, None]).all(1)
    tie = np.random.default_rng(seed).random((16, len(masks)))
    configs = [("".join(map(str, t)), t, None) for t in product((0, 1), repeat=6)] + [
        (f"{name}_{s}", (0, 0, 0, s, 0, 0), k)
        for name, k in [("uncertainty", 4), ("flip", 5)]
        for s in (0, 1)
    ]
    rows = []
    for name, flags, control in configs:
        start = time.perf_counter()
        hist = np.zeros(len(masks))
        events = []
        for i, features in enumerate(info):
            j = select(
                features, flags, hist, tie[i], valid[i] if flags[3] else None, control
            )
            u, v = int(centers[i]), int(ball[i, j])
            assert np.array_equal(x[u] ^ x[v], raw[masks[j]])
            ok = bool(np.array_equal(raw[u, :8], raw[v, :8]))
            hit = ok and bool(old[v] != y[u])
            if hit:
                assert int(exact(x[[v]], quantize(parent)).argmax(1)[0]) != int(
                    v & 3 == 3 or v & 12 == 12
                )
                hist[j] += 1
            events.append([u, v, j, ok, hit])
        selection = time.perf_counter() - start
        errors = [e[1] for e in events if e[4]]
        net = copy.deepcopy(parent)
        tick = time.perf_counter()
        curve = fit(net, torch.Tensor(x), torch.tensor(y), train, errors, seed + 1, 40)
        elapsed = time.perf_counter() - tick
        path = out / f"{name}.pt"
        checkpoint(net, path)
        p = exact(x, quantize(net)).argmax(1)
        rows.append(
            {
                "method": name,
                "sha": digest(path.read_bytes()),
                "selection": selection,
                "seconds": elapsed,
                "hits": len(errors),
                "first": next((k + 1 for k, e in enumerate(events) if e[4]), 17),
                "valid": sum(e[3] for e in events),
                "diversity": int((hist > 0).sum()),
                "accuracy": float((p[shift] == y[shift]).mean()),
                "aligned": float((p[aligned] == y[aligned]).mean()),
                "lost": int((dev & (old == y) & (p != y)).sum()),
                "events": events,
                "curve": curve,
            }
        )
    atomic(
        out / "done.json",
        {
            "seed": seed,
            "parent": sha,
            "attainable": int((valid & flip).any(1).sum()),
            "shared": shared,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with lock(Path("artifacts/factor_v5")):
        for seed in (11, 23, 37, 53, 71):
            out = Path("artifacts/factor_v5") / str(seed)
            if (out / "done.json").exists():
                continue
            out.mkdir(exist_ok=True)
            run(seed, out)
            print(seed, flush=True)
