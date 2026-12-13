import numpy as np
import pytest
import torch
from mechanism import pairs, penalties
from mechanism_audit import metrics, signed_test
from obstructions import analyze, independent

from reasonforge.discovery.search import edits


def test_center_margin_identity():
    z = torch.tensor([[5.0, 2.0], [-4.0, 3.0]], requires_grad=True)
    terms = penalties(z, torch.tensor([[1.0, 1.0], [2.0, 3.0]]))
    assert torch.allclose(terms["preserve"], terms["margin"] + terms["center"])
    grad = torch.autograd.grad(terms["center"], z)[0]
    assert torch.equal(grad[:, 0], grad[:, 1])


def test_exact_paired_signs():
    assert signed_test(np.array([1, 1, 1, 1, 1, 0])) == 1 / 16
    assert signed_test(np.array([0.0, 0.0])) == 1.0
    assert signed_test(np.array([-1, 1])) == 1.0


def test_condition_every_anchor():
    a = np.arange(48).reshape(3, 16)
    for j in range(16):
        got = independent(a, j)
        for fixed in range(16):
            assert np.array_equal(
                got[:, fixed], a[:, ((np.arange(16) ^ j) & fixed) == 0].sum(1)
            )


def test_two_clause_escape():
    # A conjunction containing both 00 and 11 is unrestricted.
    w = np.array([[1, 1, 1, 1], [0, 0, 0, 1]])
    r = analyze(np.array([0, 1, 1, 0]), np.zeros(4, int), w, 0)
    assert r["cores"] == [[0, 1]]
    assert r["two_clauses"]["other"] == 3
    r = analyze(np.array([0, 1, 1, 1]), np.zeros(4, int), w, 0)
    assert r["cores"] == [[1]] and r["two_clauses"] is None


def test_overlap_and_minimality():
    masks = edits(3, 3)
    decode = masks * 256
    p = np.zeros(2048, int)
    p[[256, 768, 1536]] = 1
    rows, overlap = pairs([0], p, masks, decode, 2)
    assert overlap == [0] and rows == [[0, 1536, 768, 6, 3]]


def test_shift_accounting():
    p = np.zeros(16384, int)
    q = p.copy()
    q[:5] = 1
    y = p.copy()
    y[:4] = 1
    mask = np.ones(len(y), bool)
    r = metrics(p, q, y, mask, mask, mask, [])
    assert r["gain"] == 4 and r["lost"] == 1 and r["changed"] == 5
    assert r["shift"] - (p == y).mean() == pytest.approx(3 / len(y))
