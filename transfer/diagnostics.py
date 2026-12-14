"""Finite, anchor-relative diagnostics. Sets of offsets use the same anchor."""

import numpy as np
import torch

from reasonforge.lab.geometry import cosine


def signatures(edits, s, n):
    e = np.asarray(edits, dtype=int)[:, None]
    return (e & np.array(s, int)) == 0, (e & np.array(n, int)) == n


def coverage(edits, s, n, take):
    # micro counts: hit SR, feasible SR, hit clauses, feasible clauses, joint states, feasible states
    sr, nr = signatures(edits, s, n)
    joint = np.zeros((len(edits), 0), bool)
    if len(s) > 1:
        i, j = np.triu_indices(len(s), 1)
        states = 2 * sr[:, i] + sr[:, j]
        joint = (states[:, :, None] == np.arange(4)).reshape(len(sr), -1)
    return [
        int(x.any(0).sum()) for group in (sr, nr, joint) for x in (group[take], group)
    ]


def diversity(a, b):
    if len(a) != len(b):
        raise ValueError
    return (
        len(set(a)),
        len(set(b)),
        len(set(a) ^ set(b)),
        int(np.sum(np.asarray(a) != np.asarray(b))),
    )


def geometry(a, b):
    return cosine(a, b), float(torch.linalg.vector_norm(a - b))


def bits_gained(observed, queries, orbits=None):
    """Uniform prior on Boolean truth tables constant on each declared orbit."""

    def key(x):
        return orbits[x] if orbits is not None else x

    return len({key(x) for x in queries} - {key(x) for x in observed})


def fixtures():
    from learning.formal import reasons

    for f in (
        lambda a: a & 1,
        lambda a: (a & 1) | ((a >> 1) & 1),
        lambda a: int(a & 3 == 3 or a & 12 == 12),
        lambda a: int(a & 3 == 3 or a & 5 == 5),
        lambda a: int(a & 7 == 7 or a & 24 == 24 or a & 9 == 9),
    ):
        y = np.array([f(v) for v in range(32)])
        s, n = reasons(y, 31)
        for budget in (1, 2, 4, 8, 32):
            q = np.arange(32)
            chosen = q[:budget]
            yield s, n, budget, coverage(q, s, n, chosen)
