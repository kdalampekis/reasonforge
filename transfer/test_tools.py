from itertools import combinations

import numpy as np
import torch

from learning.formal import reasons
from transfer.diagnostics import bits_gained, coverage, diversity, fixtures, geometry


def test_orbits():
    for masks in range(16):
        query = [i for i in range(4) if masks >> i & 1]
        for equivalence in ([0, 0, 1, 1], list(range(4))):
            world = [
                tuple((j >> i) & 1 for i in equivalence)
                for j in range(1 << len(set(equivalence)))
                if not j & 1
            ]
            obs = {tuple(w[i] for i in query) for w in world}
            assert 2 ** bits_gained([0], query, equivalence) == len(obs)


def test_cover():
    assert len(list(fixtures())) == 25
    for f in range(16):
        for x in range(4):
            s, n = reasons((f >> np.arange(4)) & 1, x)
            for mask in range(16):
                a = [i for i in range(4) if mask >> i & 1]

                def counts(q, s=s, n=n):
                    return [
                        sum(any(not (d & r) for d in q) for r in s),
                        sum(any(d & r == r for d in q) for r in n),
                        sum(
                            len({(bool(d & u), bool(d & v)) for d in q})
                            for u, v in combinations(s, 2)
                        ),
                    ]

                v = coverage(range(4), s, n, a)
                assert v[::2] == counts(a) and v[1::2] == counts(range(4))
                assert diversity(a, list(reversed(a)))[2] == 0
                t = torch.tensor([float(i) for i in a])
                assert geometry(t, t)[1] == 0
