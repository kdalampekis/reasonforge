from fractions import Fraction
from itertools import combinations

import numpy as np


def bounds(weights, event, success):
    if (
        weights.ndim != 2
        or weights.dtype.kind not in "iu"
        or (weights < 0).any()
        or not np.all(weights.any(1))
    ):
        raise ValueError("invalid measures")
    values = []
    for w in weights.astype(object):
        mass = sum(w[event])
        values.append(Fraction(sum(w[event & success]), mass) if mass else None)
    supported = [v for v in values if v is not None]
    return values, min(supported, default=None), max(supported, default=None)


def robust_reason(weights, p, y, j, threshold=Fraction(19, 20)):
    if not 0 < threshold <= 1 or p[j] != y[j] or len(p) != weights.shape[1]:
        raise ValueError("query")
    n = len(p).bit_length() - 1
    if len(p) != 1 << n:
        raise ValueError("Boolean cube")
    idx = np.arange(len(p))
    for k in range(n + 1):
        for cols in combinations(range(n), k):
            event = ((idx ^ j) & sum(1 << i for i in cols)) == 0
            _, a, _ = bounds(weights, event, p == p[j])
            if a is None or a < threshold:
                continue
            _, b, _ = bounds(weights, event, y == p[j])
            if b is not None and b >= threshold:
                return {"fixed": list(cols), "decision": str(a), "truth": str(b)}
    raise ValueError("no supported solution")
