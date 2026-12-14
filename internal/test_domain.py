import numpy as np
import torch

from internal.domain import bits, extract, generate, net, selections
from internal.mechanism import envelope, gradients
from internal.train import expand


def test_pareto():
    c = np.array([0, 1, 2, 1, 3, 2])
    d = np.array([0, 0, 2, 1, 2, 4])
    assert envelope(c, d) == [(1, 0), (3, 2)]


def test_gradient():
    torch.manual_seed(9)
    m = net(17, 0)
    q, _x, y = generate(10101)
    X = bits(q, 17)
    z = m(X).detach().numpy().ravel()
    gradients(m, X, y, z)
    assert torch.allclose(m(X), expand(m, 3)(X))


def test_or():
    _, x, y = generate(10101)
    p = y.copy()
    p[x ^ 16] ^= 1
    p[x ^ 96] ^= 1
    p[x ^ 112] ^= 1
    *_, n = extract(x, p.astype(float))
    plans, _, flags = selections(x, y, p, n, np.ones((512, 17)), 11)
    assert flags["mini"].sum() == 64
    assert flags["smallest"].sum() == 32
    assert not flags["mini"][x ^ 112].any()
    assert np.array_equal(y[plans["matched"]], y[plans["minimal"]])
    assert len(plans["gradient"]) == 16
