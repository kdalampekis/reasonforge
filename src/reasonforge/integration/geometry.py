from itertools import combinations

import numpy as np
from scipy.spatial import cKDTree


def entropy(*variables):
    _, n = np.unique(np.column_stack(variables), axis=0, return_counts=True)
    p = n / n.sum()
    return float(-p @ np.log2(p))


def information(h, y, a):
    hz = entropy(h)
    hy = entropy(y)
    hyz = entropy(h, y)
    return {
        "HZ": hz,
        "IYZ": hy + hz - hyz,
        "IAZ": entropy(a) + hz - entropy(h, a),
        "IYX_Z": hyz - hz,
        "IAZ_Y": entropy(a, y) + hyz - hy - entropy(a, y, h),
    }


def near(h, y, radius=0.1):
    if radius < 0 or len(np.unique(y)) != 2:
        raise ValueError("binary classes")
    left, right = [np.flatnonzero(y == v) for v in (0, 1)]
    dist, j = cKDTree(h[right]).query(h[left])
    k = int(dist.argmin())
    return {
        "pair": [int(left[k]), int(right[j[k]])],
        "distance": float(dist[k]),
        "near": int(np.count_nonzero(dist <= radius)),
        "total": len(left),
    }


def lookup(h, source, required):
    """Join equal-feature and equal-source rows. Components must have one label."""
    if (
        h.dtype.kind not in "iu"
        or len(source) != len(h)
        or any(i < 0 or i >= len(h) or y not in (0, 1) for i, y in required.items())
    ):
        raise ValueError("domain")
    parent = list(range(len(h)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for keys in (source.tolist(), [row.tobytes() for row in h]):
        seen: dict = {}
        for j, key in enumerate(keys):
            i = seen.setdefault(key, j)
            parent[find(i)] = find(j)
    fixed: dict = {}
    for i, y in required.items():
        k = find(i)
        if k in fixed and fixed[k][1] != y:
            return {"status": "INFEASIBLE", "conflict": [fixed[k][0], i]}
        fixed[k] = (i, y)
    pred = [fixed.get(find(i), (None, 0))[1] for i in range(len(h))]
    return {"status": "FEASIBLE", "pred": pred}


def extensions(h, source, required, library):
    trials = []
    for width in range(library.shape[1] + 1):
        for subset in combinations(range(library.shape[1]), width):
            a = lookup(np.column_stack((h, library[:, subset])), source, required)
            trials.append(dict(subset=list(subset), **a))
            if a["status"] == "FEASIBLE":
                return trials
    return trials
