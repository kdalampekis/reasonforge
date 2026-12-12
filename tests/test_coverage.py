import numpy as np
from alignment import align
from image_audit import local_minimum, logits

from reasonforge.core import bits
from reasonforge.data import world
from reasonforge.p3.domain import groups
from reasonforge.solver import exact
from scripts.coverage import real_box


def test_alignment():
    X = bits(3)
    for p in bits(8):
        q = align(p, [(0, 1), (2,)])
        assert np.all(q[X[:, 2] == 1])
        assert q[3] == 1 and q[1] == q[2] == 0 and q[0] == p[0]


def test_box():
    w = [(np.array([[0], [256]]), np.array([0, -128]))]
    assert real_box(w, np.array([1]), (0,), 1)["status"] == "PROVED"
    assert real_box(w, np.array([1]), (), 1)["status"] == "REFUTED"


def test_exact_patch():
    X = bits(3)
    code = np.stack([X.prod(1), X[:, 0], np.zeros(8), X[:, 1] ^ X[:, 2]], 1)
    assert local_minimum(code).tolist() == [1, 1, 0, 6]
    w = [(np.arange(9).reshape(3, 3), np.array([4, 3, 2]))]
    assert np.array_equal(logits((255 * X).astype(np.uint8), w), 255 * exact(X, w))
    assert groups(world("D0")).shape == (256, 16)
