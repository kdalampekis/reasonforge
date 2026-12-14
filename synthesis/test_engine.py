import numpy as np

from synthesis.model import decisions, native, tables


def test_solver():
    g = np.random.default_rng(45)
    f = native()
    masks = np.arange(1 << 8)
    cuts = (masks[:, None] >> np.arange(16)) & 1
    for _ in range(10):
        a = g.integers(-7, 8, size=(19, 17))
        a[:, 9:] = 0
        err = a[:, 0] < 0
        wrong = (cuts @ a[:, 1:].T + a[:, 0]) < 0
        c = (~wrong[:, err]).sum(1)
        d = wrong[:, ~err].sum(1)
        _, b, m, _ = f(a, err)
        for j in range((~err).sum() + 1):
            assert b[j] == c[d <= j].max() and d[m[j]] <= j
        selected = g.choice(len(a), 5, replace=False)
        j, *_ = f(a[selected])
        ok = masks[~wrong[:, selected].any(1)]
        assert j == min(ok, key=lambda i: (int(i).bit_count(), i), default=-1)


def test_tie():
    H = np.eye(16)
    y = np.arange(16) % 2
    A, _ = tables(H, np.ones(16), 0.0, y)
    assert decisions(A, 0, y).all()
    assert not decisions(A, 65535, y).any()
