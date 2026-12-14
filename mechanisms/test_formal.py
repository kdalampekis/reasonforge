import numpy as np

from learning.formal import reasons
from mechanisms.design import COUNTS, I, J, covers, make, primes, relations


def test_primes():
    for p in [I * 0, I % 2, np.random.default_rng(4).integers(2, size=512)]:
        q = primes(p)
        for a in [0, 12, 111, 293, 511]:
            assert sorted(q[covers(q, np.array([a]))[0], 0]) == reasons(p, a)[0]


def test_tasks():
    for m in COUNTS:
        for k in range(10):
            seed, _x, y, u, h, _t, _, _, _, truth = make(m, k)
            v = np.setdiff1d(J, u % 256)
            assert len(v) == 192 and len(np.unique(y[u[:32]])) == 2
            assert (h[v][h[v].sum(1) == 1].sum(0) > 0).all()
            assert np.array_equal(h.any(1), y[J])
            assert np.array_equal(y, y[I ^ 256])
            assert np.array_equal(covers(truth[truth[:, 2] == 1], I).any(1), y)
            r = relations(u % 256, y[u], seed)
            assert (r["first"] >= r["complete"]).all() and r["shuffled"].sum() == r[
                "complete"
            ].sum()
