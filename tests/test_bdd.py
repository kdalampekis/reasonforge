"""Independent reduced ordered decision diagram oracle, ascending bit order."""

import numpy as np

from reasonforge.core import Table, bits
from reasonforge.explain import subsets


def diagram(y):
    nodes = {}
    unique = {}

    def compile_rows(i, labels):
        if np.all(labels == labels[0]):
            return int(labels[0])
        low = compile_rows(i + 1, labels[::2])
        high = compile_rows(i + 1, labels[1::2])
        if low == high:
            return low
        key = (i, low, high)
        j = unique.setdefault(key, 2 + len(unique))
        nodes[j] = key
        return j

    root = compile_rows(0, y)

    def reachable(j, x, S):
        if j < 2:
            return {j}
        i, low, high = nodes[j]
        if i in S:
            return reachable(high if x[i] else low, x, S)
        return reachable(low, x, S) | reachable(high, x, S)

    return lambda x, S: reachable(root, x, S)


def test_bdd_conditioning():
    X = bits(4)
    rng = np.random.default_rng(123)
    for j in range(200):
        y = rng.integers(2, size=len(X))
        t = Table(X, y)
        x = X[j % 16]
        outcome = diagram(y)
        for S in subsets(4):
            reachable = outcome(x, S)
            for i in range(4):
                assert outcome(x, (*S, i)) <= reachable
            r = t.check(x, S, int(y[j % 16]))
            assert (r.status == "PROVED") == (len(reachable) == 1)
            if r.witness is not None:
                assert outcome(r.witness, range(4)) == {1 - y[j % 16]}
