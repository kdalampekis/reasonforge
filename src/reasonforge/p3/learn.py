import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..training import penalty


def contrastive(a: torch.Tensor, b: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    z = F.normalize(a) @ F.normalize(b).T / 0.2
    mask = (y[:, None] == y[None, :]) & ~torch.eye(len(y), dtype=torch.bool)
    return F.cross_entropy(z.masked_fill(mask, -torch.inf), torch.arange(len(y)))


@torch.no_grad()
def influence(
    net: nn.Sequential,
    X: torch.Tensor,
    Y: torch.Tensor,
    train: np.ndarray,
    witness: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Negative first-order validation loss change for upweighting a training point."""
    h = net[:-1](X).double()
    h = torch.cat([h, torch.ones(len(X), 1)], 1)
    p = net(X).double().softmax(1)[:, 1]
    grad = (p - Y)[:, None] * h
    v = h[train]
    H = v.T @ ((p[train] * (1 - p[train]))[:, None] * v) / len(
        train
    ) + 0.01 * torch.eye(h.shape[1], dtype=torch.double)
    direction = torch.linalg.solve(H, grad[witness].mean(0))
    return (grad @ direction).numpy(), float(torch.linalg.cond(H))


def optimizer(net: nn.Sequential, n: int, head: bool) -> torch.optim.Optimizer:
    if head:
        for param in net[:-1].parameters():
            param.requires_grad_(False)
    return torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
        lr=0.0003 if n == 12 else 0.0001,
        weight_decay=0.0001,
    )


class Update:
    def __init__(
        self,
        net: nn.Sequential,
        X: torch.Tensor,
        Y: torch.Tensor,
        train: np.ndarray,
        g: np.ndarray,
        seed: int,
        head: bool = False,
    ):
        self.net, self.X, self.Y, self.train, self.g = net, X, Y, train, g
        self.opt = optimizer(net, X.shape[1], head)
        self.rng = np.random.default_rng(seed + 777)
        self.curve: list[list[float]] = []
        self.weights = torch.ones(4) / 4
        with torch.no_grad():
            self.teacher = net(X).detach()
            self.anchors = train[(self.teacher[train].argmax(1) == Y[train]).numpy()]
        self.source = np.empty(len(X), int)
        self.source[g] = np.arange(len(g))[:, None]

    def fit(
        self,
        method: str,
        ids: np.ndarray,
        pairs: np.ndarray,
        S: tuple[int, ...],
        steps: int,
        code: np.ndarray,
    ) -> None:
        X, Y, net, rng = self.X, self.Y, self.net, self.rng
        hybrid = method.startswith("hybrid")
        consistency = (
            hybrid
            and method != "hybrid_no_pair"
            or method in ("pair", "contrastive_flip")
        )
        regularize = hybrid and method != "hybrid_no_grad" or method == "gradient"
        preserve = hybrid and method != "hybrid_no_keep" or method == "preserve"
        if (consistency or method in ("pair_ce", "representation")) and not len(pairs):
            raise ValueError("no validated pairs")
        for _ in range(steps):
            idx = rng.choice(self.train, 128)
            if method in ("random", "uniform", "adversarial"):
                size = 128 if method == "uniform" else 32
                options = self.g[self.source[idx[:size]]]
                if method == "adversarial":
                    with torch.no_grad():
                        loss = F.cross_entropy(
                            net(X[options.flatten()]),
                            Y[options.flatten()],
                            reduction="none",
                        )
                        col = loss.view(size, -1).argmax(1).numpy()
                else:
                    col = rng.integers(options.shape[1], size=size)
                idx[:size] = options[np.arange(size), col]
            elif method in ("pair", "contrastive_flip", "representation", "pair_ce"):
                chosen = pairs[rng.integers(len(pairs), size=32)]
                idx[:32] = chosen[:, 1]
            elif len(ids) and method not in (
                "continued",
                "gradient",
                "dro",
                "hybrid_no_ce",
            ):
                idx[:32] = rng.choice(ids, 32)
            x = X[idx].requires_grad_(regularize)
            y = Y[idx]
            logit = net(x)
            ce = F.cross_entropy(logit, y)
            extra = ce.new_zeros(())
            if method == "dro":
                bucket = 2 * y + torch.tensor(code[idx])
                losses = F.cross_entropy(logit, y, reduction="none")
                means = torch.stack(
                    [
                        losses[bucket == k].sum() / (bucket == k).sum().clamp_min(1)
                        for k in range(4)
                    ]
                )
                self.weights *= torch.exp(0.05 * means.detach())
                self.weights /= self.weights.sum()
                ce = self.weights @ means
            if regularize:
                extra = extra + 0.1 * penalty(logit, x, y, S)
            if consistency:
                pair = pairs[rng.integers(len(pairs), size=32)] if hybrid else chosen
                extra = extra + F.mse_loss(net(X[pair[:, 0]]), net(X[pair[:, 1]]))
            if method == "representation":
                extra = extra + contrastive(
                    net[:-1](x[:32]), net[:-1](X[chosen[:, 0]]), y[:32]
                )
            if preserve:
                keep = rng.choice(self.anchors, 32)
                extra = extra + F.mse_loss(net(X[keep]), self.teacher[keep])
            self.opt.zero_grad()
            (ce + extra).backward()
            norm = nn.utils.clip_grad_norm_(
                net.parameters(), float("inf"), error_if_nonfinite=True
            )
            self.opt.step()
            self.curve.append([ce.item(), extra.item(), norm.item()])
