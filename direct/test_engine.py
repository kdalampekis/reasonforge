import numpy as np

from acquisition.core import net
from direct.engine import I, cover, groups, panel, predict, primes, step


def test_design():
    seen = set()
    for seed, y, pool, u, rules, bits in panel():
        seen.add(y.tobytes())
        assert len(u) == 12 and len(pool) == 48 and y[rules.any(0)].all()
        for bit in bits:
            assert np.array_equal(y, y[I ^ bit]) and np.isin(pool ^ bit, pool).all()
        p = predict(net(seed))
        r = primes(p)
        assert np.all(cover(r).any(0)) and np.all(~cover(r) | (p == r[:, 2, None]))
        g, h = [groups(k, r, u, y[u], seed) for k in ["fresh", "shuffled"]]
        assert np.array_equal(g.sum(1), h.sum(1))
        assert np.array_equal(np.sort(g.sum(0)), np.sort(h.sum(0)))
    assert len(seen) == 24


def test_grad():
    seed, y, pool, u, rules, bits = next(panel())
    m = net(seed)
    r = primes(predict(m))
    step(m, u, y[u], pool, rules, bits[0], "fresh", r, [], seed, 1)
    assert any(
        not a.equal(b)
        for a, b in zip(m.parameters(), net(seed).parameters(), strict=True)
    )
