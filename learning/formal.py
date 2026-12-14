"""Finite complete reasons. Bit i is the literal X_i=x_i of the anchor."""

from itertools import product

import numpy as np


def closure(flags):
    z = flags.copy()
    step = 1
    while step < len(z):
        a = z.reshape(-1, 2 * step)
        a[:, step:] |= a[:, :step]
        step *= 2
    return z


def minimal(flags):
    low = closure(flags)
    keep = low.copy()
    step = 1
    while step < len(low):
        keep.reshape(-1, 2 * step)[:, step:] &= ~low.reshape(-1, 2 * step)[:, :step]
        step *= 2
    return np.flatnonzero(keep).tolist()


def reasons(y, x):
    n = len(y)
    if not 0 <= x < n or n & (n - 1) or not np.isin(y, [0, 1]).all():
        raise ValueError("incomplete cube or invalid input")
    flip = y[np.arange(n) ^ x] != y[x]
    congruent = ~closure(flip)
    sr = minimal(congruent[::-1])
    nr = minimal(flip)
    # Independently reconstruct both normal forms and replay every contrast.
    edits = np.arange(n)
    dnf = np.zeros(n, bool)
    cnf = np.ones(n, bool)
    for s in sr:
        dnf |= (edits & s) == 0
    for t in nr:
        if not flip[t]:
            raise ArithmeticError("counterexample mismatch")
        cnf &= (edits & t) != t
    if not (np.array_equal(dnf, congruent) and np.array_equal(cnf, dnf)):
        raise ArithmeticError("reason mismatch")
    return sr, nr


def abstract(delta, x, general=False):
    """Full Cartesian finite product only. Successive state quantification or selection."""
    if (
        delta.dtype != bool
        or len(x) != delta.ndim
        or any(not 0 <= a < n for a, n in zip(x, delta.shape, strict=True))
        or not delta[x]
    ):
        raise ValueError
    f = delta.copy()
    for j, a in enumerate(x):
        fixed = np.take(f, [a], axis=j)
        if general:
            f = f & fixed
        else:
            same = (np.arange(delta.shape[j]) == a).reshape(
                [delta.shape[j] if k == j else 1 for k in range(delta.ndim)]
            )
            f = fixed & (same | f.all(axis=j, keepdims=True))
    return f


def boxes(delta, x):
    """Enumerate anchor-containing maximal boxes and retain variable-minimal ones."""
    sets = [
        [tuple(i for i in range(n) if s >> i & 1) for s in range(1 << n) if s >> a & 1]
        for n, a in zip(delta.shape, x, strict=True)
    ]
    good = [b for b in product(*sets) if delta[np.ix_(*b)].all()]
    prime = [
        b
        for b in good
        if not any(
            c != b and all(set(u) <= set(v) for u, v in zip(b, c, strict=True))
            for c in good
        )
    ]
    scope = lambda b: {i for i, t in enumerate(b) if len(t) < delta.shape[i]}
    return [b for b in prime if not any(scope(c) < scope(b) for c in prime)]
