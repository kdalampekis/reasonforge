import ctypes as ct
import sys
import time
from pathlib import Path

import numpy as np
from core import caps, orders, rng, root, source

lib = ct.CDLL(str(root / "compile-1/cold.dylib"))
fn = lib.run
ptr = ct.c_void_p
fn.argtypes = [ptr, *[ct.c_int] * 6, ptr, ptr, ptr]


def call(w, x, wide, o, arm, cap, g, a):
    c = g.bit_generator.ctypes
    limit = 128 if arm >= 0 and not cap else [696, 696, 696, 16, 136][o]
    return fn(
        w.ctypes.data,
        int(x),
        wide,
        [0, 2, 1, 1, 1][o],
        arm,
        limit,
        cap,
        c.state,
        c.next_uint64,
        a.ctypes.data,
    )


def main(d):
    b = int(d.name[-1])
    timers = np.empty((10000, 2), np.uint32)
    lib.timers(ptr(timers.ctypes.data))
    np.save(d / "timers.npy", timers)
    data = np.zeros((128, 2, 25, 696, 8), np.uint32)
    length = np.zeros(data.shape[:3], np.int32)
    schedule = []
    with source(b, "opaque.npz") as z:
        for j in range(8):
            w = z[f"w{j}"]
            assert w.dtype == np.float64 and w.flags.c_contiguous
            for s, x in enumerate(z[f"x{j}"]):
                i = 16 * j + s
                seq = rng(b, i, 0, 0, "execution").permutation(np.arange(5, 25))
                schedule.append(seq)
                for r in range(2):
                    for k in [*range(5), *(seq if r == 0 else seq[::-1])]:
                        arm = (k - 5) % 5 if k >= 5 else -1
                        o = k if k < 5 else 2 if arm == 3 else 0
                        length[i, r, k] = call(
                            w,
                            x,
                            j % 2,
                            o,
                            arm,
                            caps[(k - 5) // 5] if k >= 5 else 0,
                            rng(b, i, r, orders[o], "order"),
                            data[i, r, k],
                        )
    assert (
        length[:, :, :10] == [696, 696, 696, 16, 136, 128, 128, 128, 128, 128]
    ).all()
    print(length.sum() + length.size, np.median(timers, axis=0))
    start = time.monotonic()
    np.savez_compressed(d / "events.npz", data=data, length=length, schedule=schedule)
    print("write", time.monotonic() - start)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
