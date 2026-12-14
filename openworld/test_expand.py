import numpy as np

from acquisition.core import B, I
from openworld.expand import compile_table, expand


def test_example():
    p = (B[:, 0] | B[:, 1]).astype(bool)
    truth = ((B[:, 0] & B[:, 5]) | B[:, 1]).astype(bool)
    d = {3: 1, 32: 0, 1: 0, 33: 1}
    t, i, _, _, info = expand(p, d, I)
    assert info["reject"] and info["reveal"] and info["misses"] == 0
    assert (t == truth).all(1).any()
    assert np.array_equal(compile_table(t[i])[0], t[i])
    for f in [I > 100, I >= 0, truth]:
        compile_table(f)
