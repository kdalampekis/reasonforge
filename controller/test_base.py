import numpy as np

from controller.base import H, tasks, teach


def test_splits():
    t = list(tasks())
    assert len(t) == len({r[2].tobytes() for r in t}) == 24
    for _, _, y, pool, test, _ in t:
        assert not set(pool) & set(test) and not (H == y).all(1).any()
        assert np.array_equal(teach(H, pool, H[2, pool], pool, H[2]), H[2])
