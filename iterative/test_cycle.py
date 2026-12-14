import numpy as np

from iterative.train import SEEDS, choose, domain, families, generate


def test_split():
    ids = np.concatenate([generate(i, 0)[0] for i in range(6101, max(SEEDS) + 1)])
    assert len(set(ids)) == 240


def test_menu():
    q, x, y = domain(6117, 1)
    for z in (y, 1 - y, q >> 4 & 1):
        f = families(z, x)
        for arm in ["fresh", "shuffle", "reason", "random"]:
            c = choose(x, y, z, f, 17, 1, arm)
            assert len(set(c)) == 64 and np.all((c != x) & (y[c] == y[x]))
            assert np.array_equal(c, choose(x, y, z, f, 17, 1, arm))
            if arm != "random" and not np.array_equal(z, y):
                assert (z[c] != y[c]).all()
