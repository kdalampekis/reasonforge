import numpy as np
import torch

from iterative.extension import inputs, labels
from iterative.signals import evidence, matrix, penalty, pick


def test_controls():
    z = torch.tensor([-1.0, -2.0, -3.0, -4.0], requires_grad=True)
    y = torch.ones_like(z)
    b = torch.nn.functional.softplus(-z)

    def pair(k):
        return [
            penalty(k, matrix(list(np.array(v))), z, y, b)
            for v in ([[0, 1], [2, 3]], [[0, 2], [1, 3]])
        ]

    assert torch.allclose(*pair("mean"))
    for k in [
        "maximum",
        "hinge",
        "worst",
        "interaction",
        "variance",
        "relation",
        "lse",
        "tail",
    ]:
        assert not torch.allclose(*pair(k))


def test_semantics():
    for seed in [8101, 8102]:
        q, x, y = inputs(seed)
        assert set(labels(seed, q)) == {0, 1}
        p = y.copy()
        p[x ^ 48] ^= 1
        f, _ = evidence(x, y, p)
        assert np.array_equal(pick("hard", x, y, p, f, seed), x)
        assert np.array_equal(pick("fallback", x, y, p, f, seed), x ^ 48)
