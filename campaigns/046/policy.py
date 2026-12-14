import numpy as np
from core import ids, masks, root, size


def checked(b):
    return np.load(
        root / ("verify-retry-1" if b == 1 else f"verify-{b}") / "checked.npz"
    )


lower = [
    [j for j in range(1, i) if m & int(masks[j]) == int(masks[j])]
    for i, m in enumerate(masks)
]
sub = np.array([a + [0] * (6 - len(a)) for a in lower])
neighbors = np.array(
    [
        np.pad(j, (0, 39 - len(j)))
        for m, s in zip(masks, size, strict=True)
        for j in [np.flatnonzero((size == s) & (np.bitwise_count(masks ^ m) == 2))]
    ]
)


def pools(seq):
    seen = np.zeros(697, bool)
    flips = seen.copy()
    q = ids[seq[:, 0]]
    seen[q] = True
    flips[q] = seq[:, 1] % 2
    ref = flips[sub].sum(1)
    total = seen[sub].sum(1)
    resolved = total == (2 ** size.astype(int) - 2)
    minimum = flips & resolved & (ref == 0)
    unknown = flips & ~resolved & (ref == 0)
    stability = flips[neighbors].sum(1) / seen[neighbors].sum(1).clip(min=1)
    density = -ref / total.clip(min=1)
    return (
        flips,
        minimum,
        unknown,
        [np.zeros(697), stability, density, -size.astype(int)],
    )


def choose(use, scores):
    q = np.flatnonzero(use)
    return [q[v[q] == v[q].max()] if len(q) else q for v in scores]


def domains(k):
    return [("eq", size == k), ("le", size <= k)]
