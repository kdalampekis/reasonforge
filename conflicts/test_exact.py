import numpy as np

from conflicts.exact import extract


def test_xor():
    e = np.array([[1, 0, 1], [1, 1, 0], [1, 0, 0]], bool)
    b = extract(e)
    assert b["mus"] == [1] and b["mcs"] == [1]
    assert extract(e[:, 1:])["mcs"] == [0]


def test_dual():
    e = np.array([[1, 1, 0], [1, 0, 1]], bool)
    b = extract(e)
    assert b["mus"] == [1, 6] and b["minimum"] == [1] and b["mcs"] == [3, 5]
