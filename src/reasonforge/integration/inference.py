import numpy as np


def categorical_joint(x, y, ids, width=1):
    """P(C) product P(block | C), Laplace estimated. Return joint scores per row."""
    if not np.isin(x, [0, 1]).all() or width < 1:
        raise ValueError("binary features")
    result = np.ones((len(x), 2))
    for c in range(2):
        group = ids[y[ids] == c]
        result[:, c] = (len(group) + 1) / (len(ids) + 2)
        for j in range(0, x.shape[1], width):
            a = x[:, j : j + width]
            z = a @ (1 << np.arange(a.shape[1]))
            size = 1 << a.shape[1]
            result[:, c] *= (1 + np.bincount(z[group], minlength=size)[z]) / (
                len(group) + size
            )
    return result


def posterior(joint):
    if not np.isfinite(joint).all() or (joint < 0).any() or (joint.sum(1) == 0).any():
        raise ValueError("unsupported observation")
    return joint[:, 1] / joint.sum(1)


def marginalize(x, joint, seen):
    _, index = np.unique(x[:, seen], axis=0, return_inverse=True)
    totals = np.column_stack([np.bincount(index, weights=w) for w in joint.T])
    return posterior(totals)[index]


def evaluate(p, y):
    error = 0.0
    bins = np.minimum((10 * p).astype(int), 9)
    for k in np.unique(bins):
        select = bins == k
        error += select.mean() * abs(p[select].mean() - y[select].mean())
    return {
        "accuracy": float(((p > 0.5) == y).mean()),
        "brier": float(((p - y) ** 2).mean()),
        "ece": float(error),
        "nll": float(-np.log(np.where(y, p, 1 - p).clip(1e-12)).mean()),
    }
