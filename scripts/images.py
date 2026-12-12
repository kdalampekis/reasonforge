import time
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .fetch_idx import read
else:
    from fetch_idx import read
from torch import nn
from torch.nn import functional as F

from reasonforge.core import array_id, digest, environment
from reasonforge.memory import atomic, lock
from reasonforge.training import checkpoint


def paint(x: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
    if (
        x.shape[1:] != (1, 32, 32)
        or len(code) != len(x)
        or not torch.all((code >= 0) & (code < 8))
    ):
        raise ValueError("shape/code")
    out = x.clone()
    for j in range(3):
        out[:, 0, :2, 4 + j * 8 : 12 + j * 8] = ((code >> j) & 1)[:, None, None].float()
    return out


def model(kind: str) -> nn.Sequential:
    if kind == "mlp":
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 10),
        )
    if kind != "cnn":
        raise ValueError(kind)
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.AvgPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.AvgPool2d(2),
        nn.Flatten(),
        nn.Linear(2048, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )


@torch.no_grad()
def scores(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return torch.cat([net(z) for z in x.split(128)])


def learn(
    net: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    seed: int,
    epochs: int,
    mode: str,
    extra: tuple | None = None,
) -> list:
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.001 if mode == "base" else 0.0003, weight_decay=0.0001
    )
    curve = []
    for _ in range(epochs):
        losses = []
        for idx in torch.randperm(len(x), generator=gen).split(128):
            a, b = x[idx], y[idx]
            if mode == "random":
                a[:32] = paint(a[:32], torch.randint(8, (32,), generator=gen))
            if mode == "failure":
                assert extra is not None
                i = torch.randint(len(extra[0]), (32,), generator=gen)
                a[:32], b[:32] = extra[0][i], extra[1][i]
            logits = net(a)
            loss = F.cross_entropy(logits, b)
            if mode == "consistency":
                z = paint(a[:32], torch.randint(8, (32,), generator=gen))
                loss = loss + F.mse_loss(logits[:32], net(z))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                net.parameters(), float("inf"), error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.item())
        curve.append(float(np.mean(losses)))
    return curve


def split(raw: np.ndarray) -> np.ndarray:
    _, idx = np.unique(raw.reshape(len(raw), -1), axis=0, return_index=True)
    return np.random.default_rng(101).permutation(idx)


def trial(
    path: Path,
    raw: np.ndarray,
    labels: np.ndarray,
    ids: np.ndarray,
    kind: str,
    seed: int,
    clean: bool,
) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    tr, rep, dev = [
        rng.choice(a, n, replace=False)
        for a, n in zip(
            np.split(ids, [len(ids) * 8 // 10, len(ids) * 9 // 10]), (2400, 400, 500)
        )
    ]

    def batch(i):
        return F.pad(torch.Tensor(raw[i][:, None]) / 255, (2, 2, 2, 2)), torch.tensor(
            labels[i], dtype=torch.long
        )

    x, y = batch(tr)
    u, v = batch(rep)
    z, t = batch(dev)

    def codes(b):
        if clean:
            return torch.tensor(rng.integers(8, size=len(b)))
        return ((b % 2) ^ torch.tensor(rng.random(len(b)) > 0.95).long()) * 7

    traincodes = codes(y)
    x = paint(x, traincodes)
    iid = codes(t)
    independent = torch.tensor(rng.integers(8, size=len(t)))
    net = model(kind)
    extra = (u[:0], v[:0])
    result = {
        "sources": {"train": tr.tolist(), "repair": rep.tolist(), "dev": dev.tolist()},
        "train_codes": traincodes.tolist(),
        "iid": iid.tolist(),
        "independent": independent.tolist(),
        "rows": [],
    }
    for mode in (
        ["base"]
        if clean
        else ["base", "continued", "random", "failure", "consistency", "crop"]
    ):
        if mode != "base":
            net.load_state_dict(torch.load(path / "base.pt", weights_only=True))
        if mode == "failure" and not len(extra[0]):
            continue
        start = time.perf_counter()
        curve = (
            learn(
                net,
                x,
                y,
                seed + 10,
                6 if mode == "base" else 2,
                mode,
                extra if mode == "failure" else None,
            )
            if mode != "crop"
            else []
        )
        seconds = time.perf_counter() - start
        checkpoint(net, path / f"{mode}.pt")
        if mode == "base":
            good = scores(net, paint(u, 7 * (v % 2))).argmax(1) == v
            other = paint(u, 7 * (1 - v % 2))
            fail = good & (scores(net, other).argmax(1) != v)
            extra = (other[fail], v[fail])
            result["failure_ids"] = rep[fail.numpy()].tolist()
        predictions = torch.stack(
            [
                scores(
                    net, paint(z, torch.full_like(t, c if mode != "crop" else 0))
                ).argmax(1)
                for c in range(8)
            ]
        )

        def acc(c, predictions=predictions):
            return (predictions[c, torch.arange(len(t))] == t).double().mean().item()

        row = {
            "mode": mode,
            "seconds": seconds,
            "total": time.perf_counter() - start,
            "iid": acc(iid),
            "independent": acc(independent),
            "reverse": acc(7 * (1 - t % 2)),
            "vary": int((predictions != predictions[0]).any(0).sum()),
            "robust": int((predictions == t).all(0).sum()),
            "curve": curve,
            "sha": digest((path / f"{mode}.pt").read_bytes()),
            "failures": len(extra[0]),
        }
        result["rows"].append(row)
        np.save(path / f"{mode}.npy", predictions.numpy())
    return result


def main() -> None:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/images_v1")
    with lock(root):
        for name in ("mnist", "fashion"):
            raw, y = read(name)
            ids = split(raw)
            for seed in (11, 23, 37, 53, 71):
                for kind in ("mlp", "cnn"):
                    for clean in (False, True):
                        p = root / f"{name}_{kind}_{seed}_{int(clean)}"
                        if (p / "done.json").exists():
                            continue
                        p.mkdir()
                        result = trial(p, raw, y, ids, kind, seed, clean)
                        result.update(
                            dataset=name,
                            architecture=kind,
                            seed=seed,
                            clean=clean,
                            unique=len(ids),
                            split_hash=array_id(ids),
                            environment=environment(),
                            script=digest(Path(__file__).read_bytes()),
                        )
                        atomic(p / "done.json", result)
                        print(
                            p.name,
                            [(r["mode"], r["reverse"]) for r in result["rows"]],
                            flush=True,
                        )


if __name__ == "__main__":
    main()
