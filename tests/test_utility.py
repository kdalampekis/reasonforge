import numpy as np
import pytest
import torch
from utility_score import assessment, crossed, holm, source_scores, verify_weighting
from utility_train import model

from reasonforge.integration import utility as u


def test_disjoint_sources_and_anchor_eligibility():
    pieces = []
    for stage in ("development", "transfer"):
        train, repair, test = u.partition(stage)
        pieces.extend((train, repair, test))
        _, draws, anchors = u.design(stage, 401)
        assert np.isin(draws % 1024, train).all()
        assert np.isin(anchors % 1024, repair).all()
        assert not u.disagreement(anchors).any()
        assert np.array_equal(u.labels(u.expand(test)), np.repeat(u.labels(test), 64))
    assert sorted(np.concatenate(pieces)) == list(range(1024))


def test_exact_unseen_shift_cells():
    ids, w = assessment()
    first, second = u.disagreement(ids).T
    for event in (first, second, first & second, first ^ second):
        verify_weighting(ids, event, source_scores(event, w))
    assert np.allclose(source_scores(first ^ second, w), np.array([[0], [0.635], [0]]))


def test_rank_minimal_subsets_and_fill():
    masks = np.arange(16)
    order, small = u.rank(masks, (masks & 3) != 0, np.random.default_rng(1))
    assert set(masks[small]) == {1, 2}
    assert len(set(order)) == 8
    assert small[order].tolist() == [
        True,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert not u.rank(masks, masks < 0, np.random.default_rng(1))[0]


def test_ridge_ignores_parent_offsets_and_replication():
    x = np.array([[1.0, 0], [2, 0], [3, 0]])
    y = np.arange(3.0)
    a = u.ridge([(x, y), (x, -2 * y)])
    b = u.ridge([(np.tile(x, (3, 1)) + 100, np.tile(y, 3) - 7), (x, -2 * y)])
    assert np.allclose(a, b) and a[1] == 0 and a[0] < 0


def test_control_order_capacity_and_ties():
    c = np.array([[0, i, int(i == 15)] for i in range(1, 16)])
    p = u.policies(c, np.zeros(len(c)), 101)
    assert np.array_equal(p["random"], p["learned"])
    assert p["minimal"][0] == 14 and set(p["minimal"][1:5]) == {0, 1, 3, 7}
    assert len(p["all"]) == 15
    assert all(len(v) == 0 for v in u.policies(c[:0], np.array([]), 101).values())


def test_repair_rejects_padding_and_replays_without_mutating_parent():
    perm, draws, _ = u.design("development", 201)
    net = model("original", 201)
    initial = [p.detach().clone() for p in net.parameters()]
    engine = u.Repair(net, perm, draws, np.array([[0, 1024, 1]]), 201)
    for bad in ([1], [-1], [0, 0]):
        with pytest.raises(ValueError):
            engine.fit(bad)
    child, a = engine.fit([0])
    _, b = engine.fit([0])
    assert a == b and len(a) == 40
    assert all(
        torch.equal(x, y) for x, y in zip(initial, net.parameters(), strict=True)
    )
    assert any(
        not torch.equal(x, y) for x, y in zip(initial, child.parameters(), strict=True)
    )


def test_holm_requires_all_positive_and_crossed_keeps_pairing():
    rows = [{"effect": 1, "p": p} for p in [0.021, 0.01, 0.011]]
    assert holm(rows)
    assert np.allclose([r["holm"] for r in rows], 0.03)
    rows[1]["effect"] = -1
    assert not holm(rows)
    assert np.allclose(crossed(np.full((5, 7), 0.01)), 0.01)
