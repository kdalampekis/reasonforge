import numpy as np
import pytest
import torch

from reasonforge.core import Table
from reasonforge.data import fixture, world
from reasonforge.explain import greedy, independence
from reasonforge.p3.changes import Cubes, partition
from reasonforge.p3.domain import (
    dependence,
    failures,
    groups,
    mutable,
    order_budget,
    paired,
    project,
    reasons,
)
from reasonforge.p3.learn import Update, contrastive, influence
from reasonforge.training import network
from scripts.images import paint


def test_partition_cubes():
    d = world("D0")
    p = fixture(d.X)
    q = partition(p, d.y, d.y)
    assert set(q) == {0, 2} and (q == 2).sum() == 288
    assert partition(
        np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]), np.zeros(4)
    ).tolist() == [0, 1, 2, 3]
    t = Table(d.X, p)
    cubes = Cubes(p)
    for j in range(0, len(p), 73):
        assert cubes.reason(j) == sum(1 << i for i in greedy(t, j))


def test_complete_and_dependencies():
    d = world("D0")
    p = fixture(d.X)
    j = int(np.flatnonzero((d.split == "repair") & (p != d.y))[0])
    rs = reasons(d, p, [j], True)
    assert [r.fixed for r in rs] == [(8, 9, 10)]
    ids = failures(d, p, rs)
    assert j in ids
    with pytest.raises(ValueError):
        reasons(d, p, [int(np.flatnonzero(d.split == "dev")[0])])
    with pytest.raises(ValueError):
        project(d, p, np.array([int(np.flatnonzero(d.split == "dev")[0])]))
    fixed = project(d, p, ids)
    assert np.array_equal(d.y, fixed)
    assert dependence(d, p, d.mask)["pairs"] == 2 * 144 * 7
    assert dependence(d, fixed, d.mask)["pairs"] == 0
    pairs = paired(d, p, True)
    assert len(pairs) > 0
    for i, k in pairs:
        assert d.source[i] == d.source[k] and p[i] != p[k]
        assert np.sum(d.X[i] != d.X[k]) == 3 - d.X[i, 8:11].sum()
    assert len(set(d.source[order_budget(ids, d.source, 5, True, 42)])) == 5


def test_fiber():
    d = world("D1")
    p = d.X[:, 16] ^ d.X[:, 2]
    for m in [d.mask, (16,), mutable(d)]:
        assert dependence(d, p, m)["status"] == independence(Table(d.X, p), m)["status"]
    assert dependence(d, p, mutable(d))["pairs"] == 150 * 32 * 32


def test_gradients():
    a = torch.randn(4, 5, requires_grad=True)
    y = torch.tensor([0, 1, 1, 0])
    loss = contrastive(a, a, y)
    loss.backward()
    assert torch.isfinite(a.grad).all() and loss >= 0
    assert contrastive(a, a, y * 0).item() == pytest.approx(0)
    d = world("D0")
    X, Y = torch.Tensor(d.X), torch.tensor(d.y)
    train = d.draw("train", 256, 0.99, 11)
    net = network(12, 11)
    score, cond = influence(net, X, Y, train, train[:1])
    assert score[train[0]] > 0 and np.isfinite(cond)
    p = fixture(d.X)
    for arm in ("head", "hybrid", "adversarial", "dro", "representation"):
        m = network(12, 11)
        u = Update(m, X, Y, train, groups(d), 11, arm == "head")
        u.fit(
            arm,
            train[:4],
            paired(d, p) if arm != "head" else np.empty((0, 2), int),
            (8,),
            2,
            d.codes == 7 * d.y,
        )
        assert not torch.equal(m[-1].weight, net[-1].weight)
        if arm == "head":
            assert torch.equal(m[0].weight, net[0].weight)


def test_image_margin():
    x = torch.rand(8, 1, 32, 32)
    z = paint(x, torch.arange(8))
    assert torch.equal(z[:, :, 2:-2, 2:-2], x[:, :, 2:-2, 2:-2])
    assert len(z.flatten(1).unique(dim=0)) == 8
    with pytest.raises(ValueError):
        paint(x, torch.arange(8) + 1)
