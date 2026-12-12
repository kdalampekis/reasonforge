import numpy as np

from scripts.head import repair


def test_head():
    X = np.array([[0], [1]])
    layers = [(np.array([[256]]), np.zeros(1, int)) for _ in range(2)] + [
        (np.zeros((2, 1), int), np.zeros(2, int))
    ]
    r = repair(X, layers, {0: 0, 1: 1})
    assert r["l1"] == 1 and r["step"] == [1, 0]
    assert repair(X, layers, {1: 1}, 0)["status"] == "INFEASIBLE_WITHIN_CAP"
