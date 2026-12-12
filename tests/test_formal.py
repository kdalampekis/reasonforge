import numpy as np
import z3

from reasonforge.core import Table, bits
from reasonforge.data import fixture, truth
from reasonforge.explain import (
    families,
    greedy,
    independence,
    minimum,
    subsets,
    synthesize,
)
from reasonforge.solver import encode, exact, query, tree


def test_planted():
    X = bits(12)
    t = Table(X, fixture(X))
    assert greedy(t, 1792) == minimum(t, 1792) == (8, 9, 10)
    assert truth(X)[1792] == 0 and t.y[1792] == 1
    assert independence(t, (8, 9, 10))["status"] == "REFUTED"
    assert independence(Table(X, truth(X)), (8, 9, 10))["status"] == "PROVED"
    assert minimum(t, 1792, 0) is None
    assert not families(t, 1792, 1)["complete"]


def test_pixels():
    x = np.ones(64, int)

    def build(v):
        return z3.And(*[v[i] == 1 for i in (3, 17, 60)])

    def replay(z):
        return z[[3, 17, 60]].prod()

    assert query(x, (3, 17, 60), 1, build, replay).status == "PROVED"
    # Each single-bit neighbor differs, forcing that bit into every explanation.
    for i in (3, 17, 60):
        assert (
            query(x, tuple(k for k in range(64) if k != i), 1, build, replay).status
            == "REFUTED"
        )
    assert query(x, (), 1, build, replay, 0).status == "UNKNOWN"
    assert query(x, (), 1, build, lambda z: 1).status == "ERROR"


def test_spec():
    X = bits(3)
    t = Table(X, X[:, 0])
    rules = [("ab", {0: 1, 1: 1}, 1, True), ("ac", {0: 1, 2: 1}, 0, True)]
    assert set(synthesize(t, rules, {})["core"]) == {"ab", "ac"}
    r = synthesize(t, [("break", {0: 1}, 1, False)], {7: 0})
    assert r["status"] == "OPTIMAL" and np.sum(t.y != r["outputs"]) == 1
    assert Table(X, np.array(r["outputs"])).check(X[7], (0,), 1).status == "REFUTED"


def test_differential():
    rng = np.random.default_rng(42)
    X = bits(4)
    for k in range(240):
        if k % 3 == 0:
            layers = [
                (rng.integers(-256, 257, (3, 4)), rng.integers(-128, 129, 3)),
                (rng.integers(-256, 257, (2, 3)), rng.integers(-128, 129, 2)),
            ]
            y = exact(X, layers).argmax(1)

            def build(v, layers=layers):
                return encode(v, layers)
        elif k % 3 == 1:
            a, b, c = rng.integers(4, size=3)
            y = np.where(X[:, a], 1 - X[:, b], X[:, c])

            def build(v, a=a, b=b, c=c):
                return tree(v, (a, (c, 0, 1), (b, 1, 0)))
        else:
            y = rng.integers(2, size=16)

            def build(v, y=y):
                return z3.Or(
                    [z3.And([b == int(q) for b, q in zip(v, z)]) for z in X[y == 1]]
                )

        t = Table(X, y)
        j = k % 16
        x = X[j]
        good = [
            s
            for s in subsets(4)
            if all(
                label == y[j] or any(z[i] != x[i] for i in s) for z, label in zip(X, y)
            )
        ]
        minimal = [s for s in good if not any(set(r) < set(s) for r in good)]
        f = families(t, j)
        assert f["complete"] and f["minimal"] == minimal
        assert greedy(t, j) in minimal and len(minimum(t, j)) == len(good[0])
        S = tuple(np.flatnonzero(rng.integers(2, size=4)).tolist())
        result = query(
            x, S, int(y[j]), build, lambda z, y=y, t=t: y[t.index[z.tobytes()]]
        )
        assert result.status == ("PROVED" if S in good else "REFUTED")


def test_controls():
    X = bits(2)
    for y in [X[:, 0], X.prod(1), X.max(1), X[:, 0] ^ X[:, 1], np.zeros(4)]:
        t = Table(X, y)
        assert minimum(t, 3) in families(t, 3)["minimal"]
    t = Table(X[[0, 3]], np.array([0, 1]))
    assert independence(t, (0,))["status"] == "PROVED"
    assert exact(X, [(np.zeros((2, 2), int), np.zeros(2, int))]).argmax(1).sum() == 0
