from acquisition.core import F, I, members, posterior, primes, select, state, version
from learning.formal import reasons


def test_domains():
    for p in [F[0], F[90], I == 0, I >= 0]:
        q = primes(p)
        for x in I:
            assert (
                sorted(int(r[0]) for r in q if x in members(r, I)) == reasons(p, x)[0]
            )
    r = [1, 1, 1]
    assert [state(r, I[:4], d) for d in [{}, {1: 1}, {1: 1, 3: 0}, {1: 1, 3: 1}]] == [
        "unknown",
        "partial",
        "defective",
        "legitimate",
    ]


def test_posterior():
    v = version({0: 0, 63: 1})
    assert posterior([63, 63, 1], I, v) == 1
    i, r = select("combined", I - 32, {0: 0, 63: 1}, I, v, None)
    assert i not in [0, 63] and 0 <= r["ig"] <= 1
