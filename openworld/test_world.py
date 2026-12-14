import numpy as np

from openworld.world import G, H, L, errors, posterior, targets


def test_misspec():
    for _, kind, y, pool, test in targets():
        assert not set(pool) & set(test)
        assert (L == y).all(1).any()
        assert (G == y).all(1).any() == (kind != "missing")
    assert not (errors(H, {1: 0, 33: 1}) == 0).any()
    w, p = posterior({1: 0, 33: 1})
    assert w[2] == 1 and p[2] == 0.5
    assert np.isclose(posterior({})[0].sum(), 1)
