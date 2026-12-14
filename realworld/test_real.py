import json

import numpy as np

from realworld.data import R
from realworld.vision import variants


def test_protected():
    x = np.zeros((2, 12, 12, 3), np.uint8)
    m = np.ones(x.shape[:3], np.uint8)
    m[:, :5] = 2
    z = variants(x, m, 0)
    assert z.shape[1] == 8 and np.array_equal(z[:, 0], x)
    assert not z[:, :4, 5:].any() and z[:, 3, :5].any()
    assert np.array_equal(variants(x, [], 1)[:, 3, 3:-3, 3:-3], x)


def test_partition():
    for path in R.glob("*-dev"):
        ids = json.loads((path / "ids.json").read_text())
        with np.load(path / "train.npz") as a, np.load(path / "val.npz") as b:
            assert not {ids[i][1] for i in a["ix"]} & {ids[i][1] for i in b["ix"]}
            assert set(a["y"]) == set(b["y"])
