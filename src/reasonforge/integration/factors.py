import numpy as np

from ..discovery.search import explain


def scale(v):
    return (v - v.min()) / max(float(np.ptp(v)), 1e-12)


def signals(masks, z, x, train, ball):
    """Common scorer inputs only. No semantic metadata or truth."""
    p = (x[train].sum(0) + 1) / (len(train) + 2)
    logp = x @ np.log(p) + (1 - x) @ np.log(1 - p)
    bits = (masks[:, None] >> np.arange(x.shape[1])) & 1
    rows = []
    for row, b in zip(z, ball):
        sign = 1 if row[0, 1] > row[0, 0] else -1
        margin = (row[:, 1] - row[:, 0]) * sign
        flip = row.argmax(1) != row[0].argmax()
        reason, minimal = explain(masks, flip, x.shape[1])
        formal = np.isin(masks, minimal).astype(float) + 0.1 * ((masks & reason) != 0)
        approx = bits @ (margin[0] - margin[1 : 1 + x.shape[1]])
        rows.append(
            np.stack(
                [
                    scale(formal),
                    scale(approx),
                    scale(-margin),
                    scale(logp[b]),
                    scale(-abs(margin)),
                    flip.astype(float),
                ]
            )
        )
    return np.stack(rows)


def select(row, flags, history, tie, valid=None, control=None):
    f, a, m, s, p, h = flags
    if bool(s) != (valid is not None):
        raise ValueError("semantic gate")
    score = f * row[0] + a * row[1] + m * row[2] + p * row[3] + h * scale(history)
    if control is not None:
        score = row[control].copy()
    if valid is not None:
        score[~valid] = -np.inf
    score[0] = -np.inf
    if not np.isfinite(score).any():
        raise ValueError("empty proposal set")
    return int(np.lexsort((tie, -score))[0])
