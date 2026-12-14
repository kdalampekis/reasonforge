from pathlib import Path

import numpy as np

from learning.pilot import shortcut
from transfer.engine import run

selected = [
    "interact",
    "legit",
    "shuffle",
    "direct",
    "oracle",
    "random",
    "verified",
    "two",
    "complete",
    "continue",
]


def truth2(q):
    return np.where(q & 1, ((q >> 1) ^ (q >> 3)) & 1, (q >> 2) & 1)


def lookup(q):
    return np.array([0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0])[q % 16]


def generate(seed, t):
    i = (seed - 6101) * 10
    tags = np.random.default_rng(6100).permutation(256)[i : i + 10]
    g = np.random.default_rng(seed)
    x = []
    for tag in tags[:4]:
        for c in range(16):
            v = 256 * tag + c + np.arange(16) * 16
            x.append(g.choice(v[shortcut(t, v) == (truth2(v) ^ (g.random() >= 0.94))]))
    a = np.array(x)
    return tags, a, truth2(a), g


if __name__ == "__main__":
    assert np.array_equal(lookup(np.arange(16)), truth2(np.arange(16)))
    run(
        Path("artifacts/transfer/ind1"),
        range(6101, 6117),
        16,
        generate,
        lookup,
        selected,
    )
