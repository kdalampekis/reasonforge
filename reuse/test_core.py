import numpy as np
import torch

from reuse.core import Net, T, data, expand, forward, relations, risk


def test_expand():
    for j in [0, 1]:
        for mode in ["random", "guided", "fresh"]:
            m = Net()
            expand(m, j, mode, T, 1)
            assert forward(m, T)[2].shape == (64,)
            assert sum(p.numel() for p in m.parameters()) == [104, 99][j]


def test_mask():
    seed, y, tr, v = data(8, 1, 0)
    u = np.r_[tr, tr ^ 32]
    a = relations(y, u, seed)
    assert torch.all(a["first"] >= a["complete"]) and torch.all(
        a["complete"] >= a["sep"]
    )
    assert a["shuffled"].sum() == a["complete"].sum()
    assert not set(tr % 32) & set(v)
    assert risk([y, y], y, y, v)["shift"] == 0
