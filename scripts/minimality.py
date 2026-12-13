import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from value_study import deep, transfer
from vision_train import SEEDS

from reasonforge.core import bits, digest
from reasonforge.data import truth, world
from reasonforge.discovery.search import edits
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize


def upward(a):
    b = np.asarray(a, bool).copy()
    if b.ndim != 1 or len(b) == 0 or len(b) & (len(b) - 1):
        raise ValueError("cube")
    stride = 1
    while stride < len(b):
        z = b.reshape(-1, 2, stride)
        z[:, 1] |= z[:, 0]
        stride *= 2
    return b


def frontier(up):
    out = up.copy()
    for i in range(len(up).bit_length() - 1):
        step = 1 << i
        out.reshape(-1, 2, step)[:, 1] &= ~up.reshape(-1, 2, step)[:, 0]
    return np.flatnonzero(out)


def dual(flip):
    if flip[0]:
        raise ValueError("center")
    up = upward(flip)
    m = frontier(up)
    valid = ~up[::-1]
    reasons = frontier(valid)
    indicator = np.zeros_like(flip, dtype=bool)
    indicator[reasons] = True
    assert np.array_equal(~upward(indicator)[::-1], up)
    return m, reasons


def source(seed, arch):
    base = Path(f"artifacts/acquire_v4/majority_{seed}")
    a = np.load(base / "inputs.npz")
    file = (
        base / "parent.pt"
        if arch == "original"
        else Path(f"artifacts/value_v6/{seed}/parent.pt")
    )
    net = network(14, seed) if arch == "original" else deep(seed)
    net.load_state_dict(torch.load(file, weights_only=True))
    return a, net, digest(file.read_bytes())


def discover(seed, net, a, x, z, y):
    train = a["train"]
    prob = (x[train].sum(0) + 1) / (len(train) + 2)
    logp = x @ np.log(prob) + (1 - x) @ np.log(1 - prob)
    table = bits(14)
    length = table.sum(1)
    cost = table @ (1 + np.abs(np.log(prob / (1 - prob))))
    decode = table[:, np.argsort(a["perm"])] @ (1 << np.arange(14))
    local = edits(14, 3)
    tie = np.random.default_rng(seed).random((16, len(local)))
    rng = np.random.default_rng(seed + 407)
    anchors = a["centers"][:16]
    X = torch.Tensor(x[anchors]).requires_grad_(True)
    out = net(X)
    gradient = torch.autograd.grad(F.cross_entropy(out, torch.tensor(y[anchors])), X)[
        0
    ].numpy()
    rows = []
    records: dict = {}
    pool = []
    for i, j in enumerate(anchors):
        ids = j ^ decode
        sign = z[ids, 1 - y[j]] - z[ids, y[j]]
        flip = z[ids].argmax(1) != y[j]
        valid = ids % 256 == j % 256
        assert not flip[0] and np.array_equal(ids[local], a["ball"][i])
        m, r = dual(flip)
        assert len(m) > 0
        small = m[length[m] <= 3]
        f = local[flip[local]]
        keys = rng.random(len(x))
        keys[local] = tie[i]
        ordered = small[np.argsort(keys[small])]
        expected = 0.0
        for k in (1, 2, 3):
            same = f[length[f] == k]
            if len(same):
                expected += (
                    int((length[small] == k).sum()) * valid[same].mean() / len(small)
                )
        rows.append(
            {
                "source": int(j),
                "minima": m.tolist(),
                "reasons": r.tolist(),
                "local": len(small),
                "matched_expectation": expected,
                "local_valid": int(valid[small].sum()),
                "full_valid": int(valid[m].sum()),
            }
        )
        for b in ordered[:4]:
            if valid[b]:
                pool.append(int(ids[b]))

        def record(
            name,
            candidates,
            score=None,
            idx=i,
            ids=ids,
            j=j,
            valid=valid,
            flip=flip,
            keys=keys,
            m=m,
            sign=sign,
        ):
            if not len(candidates):
                candidates = local[1:]
            top = (
                candidates
                if score is None
                else candidates[score[candidates] == score[candidates].max()]
            )
            b = top[keys[top].argmin()]
            v = ids[b]
            records.setdefault(name, []).append(
                {
                    "source": int(j),
                    "target": int(v),
                    "mask": int(b),
                    "valid": bool(valid[b]),
                    "truth": bool(y[v] == y[j]),
                    "flip": bool(flip[b]),
                    "minimal": bool(b in m),
                    "hits_expected": float((valid[top] & flip[top]).mean()),
                    "signed": int(sign[b]),
                }
            )
            return b

        chosen = record("minimal", small)
        record("matched", f[length[f] == length[chosen]])
        record("full", m)
        record("shortest", m, -length)
        record("weighted", m, -cost)
        record("probability", small, logp[ids])
        record("flip", f)
        record("random", local[1:])
        overlap = np.zeros(len(x))
        overlap[small] = (
            (small[:, None] & r).astype(int)[..., None] >> np.arange(14) & 1
        ).sum((1, 2))
        record("dual", small, -overlap)
        approx = table @ (gradient[i] * (1 - 2 * x[j]))
        for k in (1, 2, 3):
            c = local[(length[local] <= k) & (local != 0)]
            record(f"l0_{k}", c, sign)
            record(f"gradient_{k}", c, approx)
    return records, rows, pool, logp


def run(seed, arch, path):
    tick = time.monotonic()
    a, net, sha = source(seed, arch)
    raw = bits(14)
    y = truth(raw)
    x = raw[:, a["perm"]]
    X = torch.Tensor(x)
    Y = torch.tensor(y)
    z = exact(x, quantize(net))
    p = z.argmax(1)
    events, cert, pool, logp = discover(seed, net, a, x, z, y)
    train = a["train"]
    dev = world("D0").split[np.arange(len(y)) % 256] == "dev"
    shift = dev & ((raw[:, 8:11].sum(1) >= 2) != y) & ((raw[:, 11:].sum(1) >= 2) != y)
    iid = dev & ((raw[:, 8:11].sum(1) >= 2) == y) & ((raw[:, 11:].sum(1) >= 2) == y)
    sets = {
        k: [v["target"] for v in vs if v["valid"] and v["flip"]]
        for k, vs in events.items()
    }
    sets["alternatives"] = pool
    sets["first4"] = pool[:4]
    sets["likely4"] = sorted(pool, key=lambda j: -logp[j])[:4]
    sets["margin4"] = sorted(pool, key=lambda j: z[j, y[j]] - z[j, 1 - y[j]])[:4]
    sets["continued"] = []
    rules = []
    for j in np.unique(train[p[train] == y[train]])[:32]:
        _, rs = dual(p != p[j] if j == 0 else (p[np.arange(len(y)) ^ j] != p[j]))
        for r in sorted(rs, key=lambda v: int(v).bit_count()):
            ids = np.flatnonzero(((np.arange(len(y)) ^ j) & r) == 0)
            if (y[ids] == y[j]).all():
                rules.append((int(j), int(r), ids))
                break
    rows = []
    for key, examples in sets.items():
        assert all(
            p[j] != y[j] and world("D0").split[j % 256] == "repair" for j in examples
        )
        for objective in ["mean", "max", "preserve"]:
            model = copy.deepcopy(net)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0007)
            rng = np.random.default_rng(seed + 1)
            curve = []
            for _ in range(40):
                b = rng.choice(train, 128)
                logits = model(X[b])
                loss = F.cross_entropy(logits, Y[b])
                if examples:
                    ce = F.cross_entropy(
                        model(X[examples]), Y[examples], reduction="none"
                    )
                    loss = loss + (ce.max() if objective == "max" else ce.mean())
                    if objective == "preserve":
                        good = p[b] == y[b]
                        loss = loss + 0.1 * F.mse_loss(
                            logits[good], net(X[b[good]]).detach()
                        )
                opt.zero_grad()
                loss.backward()
                opt.step()
                curve.append(loss.item())
            file = path / f"{key}_{objective}.pt"
            checkpoint(model, file)
            pred = exact(x, quantize(model)).argmax(1)
            rows.append(
                {
                    "method": key,
                    "objective": objective,
                    "ids": examples,
                    "curve": curve,
                    "shift": float((pred[shift] == y[shift]).mean()),
                    "iid": float((pred[iid] == y[iid]).mean()),
                    "lost": int((dev & (p == y) & (pred != y)).sum()),
                    "fixed": int((pred[examples] == y[examples]).sum()),
                    "retained": sum(
                        bool((pred[ids] == p[j]).all()) for j, _, ids in rules
                    ),
                }
            )
    result = {
        "parent": sha,
        "events": events,
        "rules": [(j, r) for j, r, _ in rules],
        "cert": cert,
        "rows": rows,
    }
    if arch == "original":
        (path / "fibers").mkdir(exist_ok=True)
        result["transfer"] = transfer(net, seed, x, y, train, path / "fibers")
    result["seconds"] = time.monotonic() - tick
    atomic(path / "done.json", result)
    print(seed, arch, len(pool), len(rules), result["seconds"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/minimal_v7")
    with lock(root):
        for seed in SEEDS:
            for arch in ("original", "deep"):
                out = root / f"{arch}_{seed}"
                out.mkdir(exist_ok=True)
                if not (out / "done.json").exists():
                    run(seed, arch, out)
