import numpy as np
import pytest

from reasonforge.core import Table, bits
from reasonforge.data import fixture, world


def test_fixture():
    X = bits(12)
    t = Table(X, fixture(X))
    assert t.check(X[1792], (8, 9, 10), 1).status == "PROVED"
    assert t.check(X[1792], (8, 9), 1).witness is not None
    with pytest.raises(ValueError):
        t.check(np.full(12, 2), (), 1)
    with pytest.raises(ValueError):
        Table(X[:0], fixture(X[:0]))
    assert np.argmax([1, 1]) == 0


@pytest.mark.parametrize("name", ["D0", "D1"])
def test_split(name):
    d = world(name)
    assert d.manifest() == world(name).manifest()
    assert len(np.unique(d.X, axis=0)) == len(d.X)
    for s in np.unique(d.source):
        assert len(set(d.split[d.source == s])) == 1
    i = d.draw("train", 4096, 1, 11)
    assert (d.split[i] == "train").all() and (d.codes[i] == 7 * d.y[i]).all()
    assert np.array_equal(i, d.draw("train", 4096, 1, 11))
    if name == "D1":
        for a, y in zip(d.X[::64], d.y[::64]):
            i, j = np.nonzero(a.reshape(8, 8)[1:-1, 1:-1])
            assert (np.ptp(i) > np.ptp(j)) == y
