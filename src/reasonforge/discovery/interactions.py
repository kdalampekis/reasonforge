from itertools import combinations
from math import comb

import numpy as np
import torch
from torch.nn import functional as F


def differences(
    values: np.ndarray, units: tuple[int, ...], context: int = 0
) -> np.ndarray:
    if len(set(units)) != len(units) or any(i < 0 or context & (1 << i) for i in units):
        raise ValueError("disjoint gates")
    v = np.zeros_like(values[0])
    for k in range(len(units) + 1):
        for subset in combinations(units, k):
            v = (
                v
                + (-1) ** (len(units) - k)
                * values[context + sum(1 << i for i in subset)]
            )
    return v


def shapley(values: np.ndarray, i: int, j: int) -> np.ndarray:
    n = len(values).bit_length() - 1
    if len(values) != 2**n or not 0 <= i < j < n:
        raise ValueError("coalition table")
    return sum(
        (
            differences(values, (i, j), s) / comb(n - 2, s.bit_count())
            for s in range(2**n)
            if not s & ((1 << i) | (1 << j))
        ),
        np.zeros_like(values[0], dtype=float),
    ) / (n - 1)


def sensitivity(net, x, y) -> dict:
    def loss(g):
        z = net[:2](x)
        z = torch.cat((z[:, :4] * g[:4], z[:, 4:]), 1)
        h = net[2:4](z)
        h = torch.cat((h[:, :4] * g[4:], h[:, 4:]), 1)
        return F.cross_entropy(net[-1](h), y)

    g = torch.ones(8, requires_grad=True)
    return {
        "gradient": torch.autograd.grad(loss(g), g)[0].tolist(),
        "hessian": torch.autograd.functional.hessian(loss, g).tolist(),
    }
