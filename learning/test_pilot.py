import numpy as np
import torch
from pilot import data, extract, model, propose, shortcut, truth


def test_menus():
    torch.manual_seed(0)
    for t in range(4):
        tags, x, y, g = data(0, t)
        assert set(tags[:4]) == set(x >> 8) and len(x) == 64
        m = model()
        a, menus = propose(m, x, y, g, *extract(m, x))
        for arm, r in a.items():
            assert len(r) == len(menus) == 128
            assert np.array_equal(r[:, 1], truth(r[:, 0]))
            assert r[:, 1].sum() == 64
            assert set(r[:, 0] >> 8) <= set(tags[:4])
            if arm not in ("counter", "single"):
                assert all(d in row[1:] for d, row in zip(r[:, 4], menus, strict=True))
            assert not r[r[:, 6] == 0, 7].any()
            assert r[r[:, 8] == 1, 7].all()
        assert set(shortcut(t, np.arange(256))) == {0, 1}
