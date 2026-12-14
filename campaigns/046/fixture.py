import numpy as np
from cold import call
from core import masks, rng

w = np.zeros(32 * 17 + 16 * 33 + 2 * 17)
w[0] = w[544] = w[-18] = 1
w[-1] = -0.5
a = np.zeros((696, 8), np.uint32)
for arm in range(5):
    n = call(w, 0, 0, 2 if arm == 3 else 0, arm, 0, rng(1, 0, 0, "C", "order"), a)
    assert n == 128 and (a[:n, 1] == a[:n, 0] % 2).all()
    assert set(a[:16, 0]) == set(masks[1:17])
    if arm in (0, 2, 4):
        assert tuple(a[n - 1, [3, 6]]) == (1, 1)
aa = np.zeros_like(a)
call(w, 0, 0, 2, -1, 0, rng(1, 0, 0, "AD", "order"), aa)
call(w, 0, 0, 2, 3, 0, rng(1, 0, 0, "AD", "order"), a)
assert np.array_equal(aa[:128, :2], a[:128, :2])
try:
    call(w, 0, 0, 0, 1, 0, None, a, validity=True)  # type: ignore[call-arg]
except TypeError:
    pass
else:
    raise AssertionError
