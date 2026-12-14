"""Finite assignment sets. The acquisition functions have no truth-table input."""

import numpy as np

from transfer.engine import families
from transfer.signals import distribution
from transfer.verify import check_families


def decompose(masks, p, observed):
    label = observed[None, :]
    return (
        masks & (label == p),
        masks & (label >= 0) & (label != p),
        masks & (label < 0),
    )


def extract(x, z):
    p = z > 0
    f = families(z, x)
    check_families(f, x, p)
    q = np.arange(len(p))
    terms = []
    owners = []
    complete = []
    minimal = []
    for j, (i, (s, n)) in enumerate(zip(x, f, strict=True)):
        e = q ^ i
        t = ((e & ~255) == 0) & ((e & np.array(s)[:, None]) == 0)
        assert np.all(p[t.any(0)] == p[i])
        terms.extend(t)
        owners.extend([j] * len(t))
        complete.append(t.any(0))
        minimal.append(np.isin(e, n))
    return np.stack(terms), np.asarray(owners), np.stack(complete), np.stack(minimal)


def rank(x, z, masks, seed):
    terms, _, complete, minimal = masks
    g = np.random.default_rng(seed)
    n = len(z)
    pool = g.permutation(np.setdiff1d(np.arange(n), x))
    result = {
        "uniform": pool[:100],
        "margin": pool[np.argsort(abs(z[pool]), kind="stable")[:100]],
    }
    features = np.stack([np.bitwise_count((i ^ pool) % 256) for i in x])
    near = features.min(0).astype(int)
    picked = []
    for _ in range(100):
        i = near.argmax()
        picked.append(pool[i])
        near = np.minimum(near, np.bitwise_count((pool[i] ^ pool) % 256))
        near[i] = -1
    result["diverse"] = np.array(picked)
    for name, rows in [
        ("contrast", minimal),
        ("complete", complete),
        ("sufficient", terms),
    ]:
        used = np.zeros(len(rows), int)
        chosen = np.zeros(len(pool), bool)
        hits = rows[:, pool]
        picks = []
        for _ in range(100):
            score = (hits / (1 + used[:, None])).sum(0)
            score[chosen] = -1
            j = score.argmax()
            if score[j] == 0:
                j = np.argmin(np.where(chosen, np.inf, abs(z[pool])))
            picks.append(pool[j])
            used += hits[:, j]
            chosen[j] = True
        result[name] = np.array(picks)
    return result


def laws(q, y, s):
    idx = np.arange(len(y)).reshape(-1, 16, 16).transpose(0, 2, 1).reshape(-1, 16)
    match = (y == s)[idx]

    def law(rate):
        v = np.zeros(len(q))
        v[idx] = np.where(
            match,
            rate / match.sum(1, keepdims=True),
            (1 - rate) / (~match).sum(1, keepdims=True),
        ) / len(idx)
        return v

    return np.stack([law(0.94), np.full(len(y), 1 / len(y)), law(0.06)])


def risk_plans(x, regions, wrong, z, env, seed):
    # Fitted nuisance marginals, uniform independent core and tag.
    est = np.concatenate(
        [np.repeat(distribution((a % 256) >> 4)[1], 16) / 32 for a in np.split(x, 2)]
    )
    assert np.isclose(est.sum(), 1)
    bad = regions & wrong
    weighted = bad @ est
    size = regions.sum(1)
    risk = bad @ env.T
    order = np.random.default_rng(seed).permutation(len(regions))
    plans = {}
    for k, v in {
        "size": size,
        "sample": np.zeros(len(size)),
        "mass": regions @ est,
        "risk": weighted,
        "error": bad.sum(1) / size,
        "worst": risk.max(1),
        "gain": bad @ (est * np.logaddexp(0, abs(z))),
    }.items():
        ids = order[np.argsort(-v[order], kind="stable")]
        plans[k] = ids[bad[ids].any(1)][:8]
    return plans, est, risk
