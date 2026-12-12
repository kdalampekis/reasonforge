from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .solver import SCALE, Layers


def network(n: int, seed: int) -> nn.Sequential:
    torch.manual_seed(seed)
    h = 16 if n == 12 else 32
    return nn.Sequential(
        nn.Linear(n, h),
        nn.ReLU(),
        nn.Linear(h, h // 2),
        nn.ReLU(),
        nn.Linear(h // 2, 2),
    )


def quantize(net: nn.Sequential) -> Layers:
    def q(t):
        return np.rint(t.detach().numpy() * SCALE).astype(np.int64)

    return [(q(m.weight), q(m.bias)) for m in net if isinstance(m, nn.Linear)]


def checkpoint(net: nn.Sequential, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(net.state_dict(), f)
    tmp.replace(path)
    net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))


def penalty(
    logits: torch.Tensor, x: torch.Tensor, y: torch.Tensor, S: tuple[int, ...]
) -> torch.Tensor:
    score = logits.log_softmax(1).gather(1, y[:, None]).sum()
    grad = torch.autograd.grad(score, x, create_graph=True)[0]
    return grad[:, list(S)].square().sum(1).mean()


def fit(
    net: nn.Sequential,
    X: torch.Tensor,
    Y: torch.Tensor,
    train: np.ndarray,
    dev: np.ndarray,
    seed: int,
    epochs: int,
    method: str = "base",
    pairs: np.ndarray | None = None,
    S: tuple[int, ...] = (),
) -> list:
    rng = np.random.default_rng(seed)
    lr = 0.003 if X.shape[1] == 12 else 0.001
    baseline = method == "base"
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr if baseline else lr / 10, weight_decay=1e-4
    )
    best = float("inf")
    curve = []
    saved = {}
    stale = 0
    for epoch in range(epochs):
        stats = []
        for idx in np.array_split(
            rng.permutation(train), int(np.ceil(len(train) / 128))
        ):
            if pairs is not None:
                sample = pairs[rng.integers(len(pairs), size=len(idx) // 4)]
                idx[: len(sample)] = sample[:, 0 if method == "I6" else 1]
            x, y = X[idx], Y[idx]
            x.requires_grad_(method == "I5")
            logits = net(x)
            ce = F.cross_entropy(logits, y)
            extra = ce.new_zeros(())
            if method == "I5":
                extra = penalty(logits, x, y, S)
            if method == "I6":
                extra = F.mse_loss(logits[: len(sample)], net(X[sample[:, 1]]))
            opt.zero_grad()
            (ce + extra).backward()
            norm = nn.utils.clip_grad_norm_(
                net.parameters(), float("inf"), error_if_nonfinite=True
            )
            opt.step()
            stats.append(
                [ce.item(), extra.item(), norm.item(), y.float().mean().item()]
            )
        with torch.no_grad():
            val = F.cross_entropy(net(X[dev]), Y[dev]).item()
        curve.append(
            {
                "epoch": epoch + 1,
                "dev_ce": val,
                "updates": len(stats),
                "ce_extra_norm_positive": np.mean(stats, 0).tolist(),
            }
        )
        if baseline:
            stale += 1
            if val < best:
                saved = {k: v.clone() for k, v in net.state_dict().items()}
                stale, best = 0, val
            if stale >= (6 if X.shape[1] == 12 else 5):
                break
    if baseline:
        net.load_state_dict(saved)
    return curve
