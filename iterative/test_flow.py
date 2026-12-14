import numpy as np

from iterative.audit import transitions


def test_again():
    now = np.array([1, 1, 0, 1], bool)
    prev = np.array([0, 0, 1, 1], bool)
    seen = np.array([0, 1, 1, 1], bool)
    assert transitions(now, prev, seen) == [3, 1, 2, 1, 1]
