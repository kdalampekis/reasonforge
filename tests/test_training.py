import numpy as np
import pytest
import torch

from reasonforge.core import Table
from reasonforge.counterexamples import edits, validate
from reasonforge.data import fixture, world
from reasonforge.experiment import Config
from reasonforge.solver import exact
from reasonforge.training import checkpoint, fit, network, penalty, quantize


def test_gradient():
    x = torch.zeros((1, 2), requires_grad=True)
    w = torch.tensor(2.0, requires_grad=True)
    logits = torch.stack([x[:, 0] * w, x[:, 1]], 1)
    loss = penalty(logits, x, torch.tensor([0]), (0,))
    loss.backward()
    assert loss.item() == pytest.approx(1) and w.grad.item() == pytest.approx(1)


def test_edits():
    d = world("D0")
    t = Table(d.X, fixture(d.X))
    pool = d.draw("repair", 128, 1, 11)
    with pytest.raises(ValueError):
        edits(d, t, 1792, (8, 9), pool, 11)
    batch = edits(d, t, 1792, (8, 9, 10), pool, 11)
    assert batch["I3"]
    for i, j in batch["I3"]:
        assert d.y[j] == 0 and t.y[j] == 1 and d.source[i] == d.source[j]
        assert validate(d, t, i, d.X[i] ^ 1) is None
    k = d.draw("dev", 2, 1, 11)[0]
    assert validate(d, t, k, d.X[k]) is None


def test_fit(tmp_path):
    d = world("D0")
    idx = d.draw("train", 512, 1, 11)
    dev = d.draw("dev", 128, 1, 11)
    X = torch.Tensor(d.X)
    Y = torch.tensor(d.y)
    models = []
    for _ in range(2):
        m = network(12, 11)
        before = m(X).detach()
        curve = fit(m, X, Y, idx, dev, 11, 6)
        assert not torch.equal(before, m(X)) and all(c["dev_ce"] >= 0 for c in curve)
        after = m(X).detach()
        checkpoint(m, tmp_path / "state.pt")
        assert torch.equal(after, m(X))
        models.append(exact(d.X, quantize(m)))
    assert np.array_equal(*models)
    with pytest.raises(ValueError):
        Config(id="../escape", seeds=[11], epochs=3, instances=3, smoke=True)
