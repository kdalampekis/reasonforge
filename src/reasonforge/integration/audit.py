from fractions import Fraction as Q
from itertools import product

import numpy as np

from ..probability import circuits as pc


def validate(p: pc.PSDD) -> None:
    """Verify right-linear scopes, branch probabilities, support and leaf masses."""
    n = p.support.n
    if (
        not 1 <= n <= 16
        or len(p.mass) != 2**n
        or len(p.support.support) != 2**n
        or sum(p.mass) != 1
    ):
        raise ValueError("distribution")
    for nodes, root in ((p.nodes, p.root), (p.support.nodes, p.support.root)):
        if not 2 <= root < len(nodes) + 2 or nodes[root - 2][0] != 0:
            raise ValueError("root")
        for j, node in enumerate(nodes, 2):
            i, l, r = node[0], node[1], node[2]
            if not 0 <= i < n or not (l or r):
                raise ValueError("scope")
            for k in (l, r):
                if (
                    not isinstance(k, int)
                    or not 0 <= k < j
                    or (k == 1 and i != n - 1)
                    or (k >= 2 and nodes[k - 2][0] != i + 1)
                ):
                    raise ValueError("order")
            if len(node) == 4:
                prob = node[3]
                if (
                    not 0 <= prob <= 1
                    or (prob == 0) != (r == 0)
                    or (prob == 1) != (l == 0)
                ):
                    raise ValueError("branch")
    for j, mass in enumerate(p.mass):
        k = p.root
        q = Q(1)
        while k > 1:
            i, l, r, prob = p.nodes[k - 2]
            if j >> i & 1:
                q *= prob
                k = r
            else:
                q *= 1 - prob
                k = l
        if (
            q != mass
            or bool(q) != p.support.accepts(j)
            or bool(q) != p.support.support[j]
        ):
            raise ValueError("mismatch")


def exhaust(n: int, seed: int) -> dict:
    if not 1 <= n <= 7:
        raise ValueError("audit cap")
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 6, 1 << n).tolist()
    counts[0] = 1
    theory = pc.compile_sdd([x > 0 for x in counts])
    p = pc.learn_psdd(theory, counts)
    validate(p)
    zeros = 0
    for e in product((-1, 0, 1), repeat=n):
        evidence = {i: b for i, b in enumerate(e) if b != -1}
        candidates = [
            i
            for i, c in enumerate(counts)
            if c and all(i >> j & 1 == b for j, b in evidence.items())
        ]
        literals = [(int(b != 1), int(b != 0)) for b in e]
        assert pc.weighted_model_count(theory, literals) == len(candidates)
        total = sum(counts[i] for i in candidates)
        assert pc.reason_coverage(p, evidence) == Q(total, sum(counts))
        mpe = pc.compute_mpe(p, evidence)
        if not candidates:
            zeros += 1
            assert mpe is None
            continue
        assert (
            mpe
            and mpe[0] in candidates
            and counts[mpe[0]] == max(counts[i] for i in candidates)
        )
        assert pc.compute_marginals(p, evidence) == [
            Q(sum(counts[i] for i in candidates if i >> j & 1), total) for j in range(n)
        ]
    return {"n": n, "seed": seed, "evidence": 3**n, "zeros": zeros}
