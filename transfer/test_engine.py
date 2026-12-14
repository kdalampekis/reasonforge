import numpy as np
import torch

from learning.pilot import truth
from transfer.engine import arms, bits, families, lossfn, net, robust, tensorize
from transfer.signals import distribution, make


def test_finite():
    g = np.random.default_rng(7)
    x = np.arange(16) + 16 * g.integers(16, size=16)
    y = truth(np.arange(256))
    z = np.where((np.arange(256) & 16) > 0, 1.0, -1.0)
    sets, w, groups, stats, _terms = make(
        x, y, z, families(z, x), np.zeros((16, 11)), g, 1
    )
    assert len(groups[0]) == 0 and len(groups[1]) == 16
    assert np.allclose(w["psdd"], w["smooth"])
    for k, p in sets.items():
        assert np.array_equal(
            p[:, ::2] % 16, np.broadcast_to(x[:, None] % 16, p[:, ::2].shape)
        )
        assert (y[p[:, 1::2]] != y[x, None]).all()
        assert (stats[k][::2] <= stats[k][1::2]).all()
        if k.endswith("Local"):
            assert np.bitwise_count((p ^ x[:, None]) >> 4).max() <= 1
    assert np.array_equal(sets["complete"], sets["one"])
    assert np.array_equal(sets["complete"], sets["two"])
    assert np.array_equal(sets["verified"], sets["complete"])
    X = bits(np.arange(256), 11)
    m = net(11, 1)
    Y = torch.tensor(y, dtype=torch.double)
    for k, kind in arms(sets, w).values():
        v = lossfn(
            m,
            X,
            Y,
            x,
            torch.tensor(w.get(k, np.ones(256) / 256)),
            sets.get(k),
            list(map(tensorize, groups)),
            kind,
        )
        assert torch.isfinite(v)
        v.backward()
    for r in range(16):
        _, mass, ac = distribution(np.array([r] * 16))
        assert mass[r] == 17 / 32
        for mask in range(16):
            assert float(
                ac.evaluate({j: r >> j & 1 for j in range(4) if mask >> j & 1})[0]
            ) == sum(mass[((np.arange(16) ^ r) & mask) == 0])
    assert (
        robust(
            torch.arange(5.0).double(), tensorize([np.array([0, 4]), np.array([1, 3])])
        )
        == 3.5
    )


def test_shuffle():
    from transfer.engine import shuffle_bins

    y = np.array([1, 0, 1, 1, 0])
    a = [np.array(i) for i in [[0, 2], [3], [1, 4], [4, 1, 1]]]
    b = shuffle_bins(a, y, 1)
    assert sorted(np.concatenate(a)) == sorted(np.concatenate(b))
    assert all(np.array_equal(y[k], y[j]) for k, j in zip(a, b, strict=True))
    assert shuffle_bins([], y, 2) == []
