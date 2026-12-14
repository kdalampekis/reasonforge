import numpy as np

from emergence.study import I, Net, design, floor, reason, tables
from learning.formal import reasons


def test_reason():
    for p in [I % 2, I * 0, np.random.default_rng(8).integers(2, size=64)]:
        for i in I:
            assert reason(p, i, I)[:2] == reasons(p, i)
    assert reason(I % 2, 0, I[::2])[:2] == ([0], [])


def test_split():
    for law in range(1, 5):
        _, y, tr, v = design(law, 11)
        assert not set(tr % 32) & set(v)
        assert floor(I, y) == 0 and floor(I * 0, y) > 0
        assert ((tr // 32) != y[tr]).sum() == 6
    tables(Net())
