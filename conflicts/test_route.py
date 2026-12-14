import numpy as np

from conflicts.route import G, H, I, fresh, rank


def test_design():
    assert len({y.tobytes() for _, _, y in fresh()}) == 40
    for g in G:
        assert all((g == row).all(1).any() for row in H)
    u = I[:16]
    y = u % 2
    b = {"mus": [3, 7], "minimum": [3]}
    for name, a in rank(u, y, I, I % 2, b).items():
        assert np.array_equal(a, rank(u ^ 32, y, I, I % 2, b)[name])
