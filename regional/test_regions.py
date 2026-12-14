import numpy as np

from regional.regions import decompose, extract, rank
from regional.train import SEEDS, problem


def test_shortcut():
    q = np.arange(4)
    g = q & 1
    pred = q > 0
    R = pred[None, :]
    good, bad, unknown = decompose(R, pred, g)
    assert (
        np.flatnonzero(good).tolist() == [1, 3]
        and np.flatnonzero(bad).tolist() == [2]
        and not unknown.any()
    )
    g[2] = -1
    _, bad, unknown = decompose(R, pred, g)
    assert not bad.any() and np.flatnonzero(unknown).tolist() == [2]


def test_budget():
    tags: set[int] = set()
    for s in SEEDS:
        q, x, y, w = problem(s)
        assert np.allclose(w.sum(1), 1)
        split = set(np.r_[q, q + 512] >> 8)
        assert not tags & split
        tags.update(split)
        if s == 9101:
            masks = extract(x, y.astype(float))
            for a in rank(x, y, masks, s).values():
                assert len(set(a)) == 100 and not set(a) & set(x)
            for m in [masks[0], masks[2]]:
                obs = np.full(len(y), -1)
                obs[x] = y[x]
                assert np.array_equal(sum(decompose(m, y, obs)), m)
