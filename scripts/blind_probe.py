import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from torch import nn
from torch.nn import functional as F

from reasonforge.core import Table, digest
from reasonforge.data import world
from reasonforge.explain import greedy
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize


def discover(t: Table, net: nn.Sequential, ids: np.ndarray) -> list:
    rows = []
    for i in ids.tolist():
        s = greedy(t, i)
        z = torch.Tensor(t.X[i].copy()).repeat(64, 1)
        z[range(64), range(64)] = 0
        with torch.no_grad():
            rank = (
                (net(z) - net(torch.Tensor(t.X[i].copy())))
                .abs()[:, int(t.y[i])]
                .argsort(descending=True)
            )
        rows.append({"row": i, "reason": s, "occlusion": rank[: len(s)].tolist()})
    return rows


def fit(
    x: torch.Tensor, y: torch.Tensor, net: nn.Sequential, idx: np.ndarray, seed: int
) -> list:
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    rng = np.random.default_rng(seed)
    curve = []
    for _ in range(12):
        vals = []
        for i in np.array_split(rng.permutation(idx), int(np.ceil(len(idx) / 128))):
            loss = F.cross_entropy(net(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                net.parameters(), float("inf"), error_if_nonfinite=True
            )
            opt.step()
            vals.append(loss.item())
        curve.append(float(np.mean(vals)))
    return curve


def shapes(seed: int, kind: str, path: Path) -> dict:
    d = world("D1")
    rng = np.random.default_rng(seed)
    net = network(64, seed)
    mask = [2, 31]
    value = d.X[:, 2] ^ d.X[:, 31]
    if kind == "background":
        mask = [
            i
            for i in range(64)
            if (i % 8 in (0, 7) or i // 8 in (0, 7)) and i not in (2, 31, 57, 5, 16)
        ]
        value = d.X[:, 61]
        d.X[:, mask] = value[:, None]
    if kind == "marker":
        mask = [2]
        d.y = d.X[:, 2].copy()
    if kind == "clean":
        mask = []
    curve = []
    if kind == "redundant":
        mask = [2, 31, 57, 5, 16, 61]
        src = Path(f"artifacts/f2_v1/{seed}")
        if (
            digest((src / "I0.pt").read_bytes())
            != json.loads((src / "results.json").read_text())["arms"][0]["hash"]
        ):
            raise ValueError("parent")
        net.load_state_dict(torch.load(src / "I0.pt", weights_only=True))
    else:
        tr = np.flatnonzero(d.split == "train")
        if kind in ("xor", "background"):
            tr = tr[d.y[tr] == value[tr]]
        idx = rng.choice(tr, 4096)
        curve = fit(torch.Tensor(d.X), torch.tensor(d.y), net, idx, seed)
    checkpoint(net, path)
    p = exact(d.X, quantize(net)).argmax(1)
    table = Table(d.X, p)
    ids = np.random.default_rng(seed + 55).choice(
        np.flatnonzero(d.split == "repair"), 20, replace=False
    )
    found = discover(table, net, ids)
    for r in found:
        i = r["row"]
        s = r["reason"]
        group = np.flatnonzero(d.source == d.source[i])
        match = group[(d.X[group][:, s] == d.X[i, list(s)]).all(1)]
        r.update(
            hit=bool(set(mask) & set(s)),
            approx=bool(set(mask) & set(r["occlusion"])),
            random=bool(set(mask) & set(rng.choice(64, len(s), replace=False))),
            violations=int((d.y[match] != p[i]).sum()),
            size=len(s),
            changed=bool(np.ptp(p[group])),
            valid_flips=int(((p[group] != p[i]) & (d.y[group] == d.y[i])).sum()),
        )
    dev = d.split == "dev"
    return {
        "table": table.id,
        "independent": float((p[dev] == d.y[dev]).mean()),
        "curve": curve,
        "probes": found,
    }


def natural(seed: int, path: Path) -> dict:
    raw, y = load_digits(return_X_y=True)
    _, idx = np.unique(raw, axis=0, return_index=True)
    tr, rep, dev = np.split(np.random.default_rng(101).permutation(idx), [1400, 1600])
    x = F.pad(torch.Tensor(raw.reshape(-1, 8, 8)) / 16, (1, 1, 1, 1))
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Flatten(), nn.Linear(100, 64), nn.ReLU(), nn.Linear(64, 10))
    curve = fit(x, torch.tensor(y), net, tr, seed)
    checkpoint(net, path)
    with torch.no_grad():
        z = x[dev]
        shifted = z.roll(1, 2)
        assert (shifted[:, :, 0] == 0).all() and torch.equal(
            shifted[:, :, 1:], z[:, :, :-1]
        )
        p, q = net(z).argmax(1).numpy(), net(shifted).argmax(1).numpy()
        a = x[rep[:20]]
        edited = a.flatten(1)[:, None, :] * (1 - torch.eye(100))[None]
        diff = (
            (net(edited.reshape(-1, 10, 10)).reshape(20, 100, 10) - net(a)[:, None])
            .abs()
            .amax(2)
        )
    return {
        "train": tr.tolist(),
        "repair": rep.tolist(),
        "dev": dev.tolist(),
        "curve": curve,
        "accuracy": float((p == y[dev]).mean()),
        "shift": float((q == y[dev]).mean()),
        "drift": float((q != p).mean()),
        "top": diff.argmax(1).tolist(),
        "flips": dev[p != q].tolist(),
    }


def main() -> None:
    root = Path("artifacts/blind_v2")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with lock(root):
        for seed in (11, 23, 37, 53, 71):
            for kind in ("xor", "background", "redundant", "marker", "clean", "digits"):
                path = root / f"{kind}_{seed}.pt"
                if path.with_suffix(".json").exists():
                    continue
                start = time.perf_counter()
                result = (
                    natural(seed, path)
                    if kind == "digits"
                    else shapes(seed, kind, path)
                )
                result.update(
                    kind=kind,
                    seed=seed,
                    seconds=time.perf_counter() - start,
                    model=digest(path.read_bytes()),
                )
                atomic(path.with_suffix(".json"), result)
                print(
                    kind,
                    seed,
                    result.get("independent", result.get("accuracy")),
                    flush=True,
                )


if __name__ == "__main__":
    main()
