from itertools import combinations

import numpy as np
import torch
from torch import nn


def integer_scores(net: nn.Sequential, x: torch.Tensor) -> np.ndarray:
    """NCHW intensities k/255. Return common-denominator integer logits."""
    a = (x.detach().numpy() * 255).astype(np.float64)
    if not np.array_equal(a, a.round()) or a.min() < 0 or a.max() > 255:
        raise ValueError("native samples only")
    a = a.astype(np.int64)
    scale = 255
    for m in net:
        if isinstance(m, nn.ReLU):
            a = np.maximum(a, 0)
        elif isinstance(m, nn.Flatten) and m.start_dim == 1 and m.end_dim == -1:
            a = a.reshape(len(a), -1)
        elif (
            isinstance(m, nn.AvgPool2d)
            and m.kernel_size == m.stride == 2
            and m.padding == 0
            and not m.ceil_mode
            and m.divisor_override is None
        ):
            n, c, h, w = a.shape
            if max(abs(int(a.min())), abs(int(a.max()))) * 4 >= 2**63:
                raise OverflowError
            a = a.reshape(n, c, h // 2, 2, w // 2, 2).sum((3, 5))
            scale *= 4
        elif isinstance(m, (nn.Linear, nn.Conv2d)) and m.bias is not None:
            wgt, bias = [np.rint(t.detach().numpy() * 256) for t in (m.weight, m.bias)]
            if not all(
                np.isfinite(t).all() and np.abs(t).max() < 2**20 for t in (wgt, bias)
            ):
                raise ValueError("invalid parameters")
            W = wgt.astype(np.int64).reshape(len(bias), -1)
            b = bias.astype(np.int64)
            bound = max(abs(int(a.min())), abs(int(a.max()))) * int(
                np.abs(W).sum(1).max()
            ) + scale * int(np.abs(b).max())
            if bound >= 2**63 or scale >= 2**63:
                raise OverflowError
            if isinstance(m, nn.Conv2d):
                if (
                    m.kernel_size,
                    m.stride,
                    m.padding,
                    m.dilation,
                    m.groups,
                    m.padding_mode,
                ) != ((3, 3), (1, 1), (1, 1), (1, 1), 1, "zeros"):
                    raise ValueError("unsupported convolution")
                n, c, h, w = a.shape
                pad = np.pad(a, ((0, 0), (0, 0), (1, 1), (1, 1)))
                windows = np.lib.stride_tricks.sliding_window_view(
                    pad, (3, 3), axis=(2, 3)
                )
                a = (
                    windows.transpose(0, 2, 3, 1, 4, 5).reshape(-1, 9 * c) @ W.T
                    + scale * b
                )
                a = a.reshape(n, h, w, -1).transpose(0, 3, 1, 2)
            else:
                a = a @ W.T + scale * b
            scale *= 256
        else:
            raise ValueError("unsupported operator")
    if a.ndim != 2:
        raise ValueError("logits")
    return a


def select(
    scores: np.ndarray, y: int, a: int, rng: np.random.Generator
) -> dict[str, int]:
    if scores.shape[0] != 8 or not 0 <= a < 8:
        raise ValueError("three code bits")
    p = scores.argmax(1)
    r = a ^ 7
    if p[a] != y or p[r] == y:
        raise ValueError("not a paired failure")
    order = [
        sum(1 << i for i in s) for k in range(1, 4) for s in combinations(range(3), k)
    ]
    mask = next(m for m in order if np.all(p[((np.arange(8) ^ r) & m) == 0] == p[r]))
    contrast = next(a ^ m for m in order if p[a ^ m] != y)
    toggle = min((1, 2, 4), key=lambda i: scores[a ^ i, y])
    margin = scores[:, y].astype(float) - np.delete(scores, y, axis=1).max(1)
    return {
        "uniform": int(rng.integers(8)),
        "error": int(rng.choice(np.flatnonzero(p != y))),
        "failure": r,
        "occlusion": a ^ toggle,
        "verified": a ^ mask,
        "contrast": contrast,
        "dependency": int(margin.argmin()),
        "hybrid": a ^ mask,
    }
