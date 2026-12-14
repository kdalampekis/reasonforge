import sys
import time
from pathlib import Path

import numpy as np
from core import ids, live, masks, root, source

out = Path(sys.argv[1])
b = int(out.name[-1])
get = live(root / f"cold-{b}")
arch = source(b, "margins.npy") > 0
v = np.zeros_like(arch)
ok = np.zeros(128, bool)
lut = np.array([256 * (n % 4 == 3) + 512 * (n // 4 % 4 == 3) for n in range(64)])


def decode(z, t):
    if np.any((z < 0) | (z > 65535)) or z.dtype.kind not in "iu":
        raise ValueError
    u = z % 1024
    if t == 3:
        u ^= lut[z // 1024]
    a, c = (258, 520) if t == 3 else (3, 12)
    return u, np.bitwise_count(u % 16) % 2 if t == 1 else (
        (u & a == a) | (u & c == c)
    ).astype(int)


for bad in [-1, 65536, 0.5]:
    try:
        decode(np.array([bad]), 3)
    except ValueError:
        pass
    else:
        raise AssertionError
cost = np.zeros(3)
with source(b, "opaque.npz") as z, source(b, "private.npz") as p:
    for i in range(128):
        j, s = divmod(i, 16)
        x = int(z[f"x{j}"][s])
        start = time.monotonic_ns()
        bits = ((x ^ masks)[:, None] >> np.arange(16)) % 2
        y = bits.astype(float)
        w = iter(z[f"w{j}"])
        for width in [96, 48, 24, 2] if j % 2 else [32, 16, 2]:
            y = y @ np.fromiter(w, float, y.shape[1] * width).reshape(
                width, -1
            ).T + np.fromiter(w, float, width)
            if width != 2:
                y = np.tanh(y) if j % 2 else y.clip(min=0)
        assert not list(w) and np.isfinite(y).all()
        pred = y[:, 1] > y[:, 0]
        assert np.array_equal(pred, arch[i])
        cost[0] += time.monotonic_ns() - start
        start = time.monotonic_ns()
        perm = p[f"perm{j}"]
        assert sorted(perm) == list(range(16))
        raw = bits @ (2**perm)
        u, label = decode(raw, j // 2)
        assert (raw[0], u[0], label[0]) == tuple(
            p[f"{k}{j}"][s - 16] for k in ("raw", "u", "y")
        )
        ok[i] = pred[0] == label[0]
        v[i] = (u == u[0]) & (label == label[0])
        cost[1] += time.monotonic_ns() - start
        start = time.monotonic_ns()
        z2 = raw % 1024
        if j >= 6:
            z2 ^= ((raw & 3072 == 3072).astype(int) * 256) ^ (
                (raw & 12288 == 12288).astype(int) * 512
            )
        labels = [
            (int(m) & 15).bit_count() % 2
            if j // 2 == 1
            else int(
                bool(
                    (m & 2 and m & (256 if j >= 6 else 1))
                    or (m & 8 and m & (512 if j >= 6 else 4))
                )
            )
            for m in z2
        ]
        assert np.array_equal(u, z2) and np.array_equal(labels, label)
        cost[2] += time.monotonic_ns() - start
        for r in range(2):
            for k in range(25):
                a = get(i, r, k)
                q = ids[a[:, 0]]
                assert min(q) > 0 and len(set(q)) == len(q)
                assert np.array_equal(a[:, 1], 2 * int(pred[0]) + (pred[q] != pred[0]))
                if k >= 5:
                    shared = get(i, r, 2 if k % 5 == 3 else 0)
                    assert np.array_equal(a[:, :2], shared[: len(a), :2])
np.savez(out / "checked.npz", ok=ok, v=v, f=arch != arch[:, 0, None], cost=cost)
print(cost, ok.sum())
