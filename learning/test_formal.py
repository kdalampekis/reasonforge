from itertools import product

import numpy as np
import pytest
from formal import abstract, boxes, reasons

from reasonforge.core import Table, bits
from reasonforge.explain import families


def test_all():
    X = bits(3)
    for code in range(256):
        y = (code >> np.arange(8)) & 1
        t = Table(X, y)
        for i in range(8):
            s, n = reasons(y, i)
            r = families(t, i)
            assert r["complete"]
            for key, m in [("minimal", s), ("contrastive", n)]:
                assert sorted(sum(1 << j for j in a) for a in r[key]) == m
            d = (y == y[i]).reshape((2,) * 3, order="F")
            cr = abstract(d, tuple(X[i]))
            assert np.array_equal(cr, abstract(d, tuple(X[i]), True))
            assert cr.flatten("F").tolist() == [
                any((i ^ k) & a == 0 for a in s) for k in range(8)
            ]


def test_admissions():
    w, f, e, g = bits(4).T
    fp = np.array([0.1, 0.2, 0.15, 0.11])
    fn = np.array([0.04, 0.30, 0.60, 0.03])
    y = 0.3 * np.where(bits(4), 1 - fn, fn).prod(1) >= 0.7 * np.where(
        bits(4), fp, 1 - fp
    ).prod(1)
    assert reasons(y, 15)[0] == [7, 9, 14]
    e, f, g, w = bits(4).T
    y = e & ((1 - f) | g | w)
    assert reasons(y, 9) == ([3, 9], [1, 10])
    assert reasons(y, 7)[0] == [5]
    with pytest.raises(ValueError):
        reasons(y[:-1], 1)
    # domain restriction changes sufficiency, outside the Cartesian theorem
    t = Table(np.array([[0, 0], [1, 1]]), np.array([0, 1]))
    assert families(t, 1)["minimal"] == [(0,), (1,)]


def test_nonbinary():
    # Fig 1a, order old, blood A/B/AB/O, weight over/norm/under.
    old, b, w = np.indices((2, 4, 3))
    d = (old == 1) & ((w == 0) | ((w == 1) & (b < 2)) | ((w == 2) & (b < 3)))
    x = (1, 0, 0)
    assert np.array_equal(abstract(d, x), (old == 1) & ((w == 0) | (b == 0)))
    assert np.array_equal(abstract(d, x, True), d)
    second = ((old == 1) & ((w != 2) | (b == 0) | (b == 3))) | ((old == 0) & (b == 1))
    assert np.array_equal(abstract(second, x), abstract(d, x))
    assert set(boxes(second, x)) == {
        ((1,), (0, 3), (0, 1, 2)),
        ((1,), (0, 1, 2, 3), (0, 1)),
    }
    assert set(boxes(d, x)) == {((1,), (0, 1), (0, 1, 2)), ((1,), (0, 1, 2, 3), (0,))}
    assert d[1, 1, 2] and not d[1, 2, 1]
    for mask in range(64):
        f = ((mask >> np.arange(6)) & 1).astype(bool).reshape(2, 3)
        for a in zip(*np.where(f), strict=True):
            for general in (False, True):
                z = abstract(f, a, general)
                for u in np.ndindex(f.shape):
                    allowed = [
                        (i,) if i == j else (i, j) if general else range(n)
                        for i, j, n in zip(a, u, f.shape, strict=True)
                    ]
                    assert z[u] == all(f[t] for t in product(*allowed))
