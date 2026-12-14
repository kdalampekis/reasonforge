import numpy as np

from acquisition.core import FORM, F
from acquisition.synthesis import compile_net


def test_entire_compiler():
    for f, terms in zip(F, FORM, strict=True):
        assert np.array_equal(compile_net(terms), f)
