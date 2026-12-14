import numpy as np

from controller.base import H
from controller.decision import bonuses, options


def test_controller():
    pool = np.arange(48)
    u = pool[:16]
    y = H[1, u]
    a, v, t = options(pool, u, y)
    b, mus, _ = bonuses(a, t[1][0], u, y)
    assert len(a) == 50 and not mus and not b.any() and v[0] == 0
    assert all(i in pool for _, i in a[2:])
