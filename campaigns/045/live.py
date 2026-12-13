import ctypes as ct
import sys
import time
from pathlib import Path

import numpy as np
from common import ARCH, POL, ROOT, TASKS, pack, seed


def run(d, p, r):
    lib = ct.CDLL(str(ROOT / "cold.dylib"))
    fn = lib.run
    ptr = ct.c_void_p
    fn.argtypes = [ptr, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ptr, ptr, ptr]
    data = np.zeros((8, 16, 2, 696, 6), dtype=np.uint32)
    counts = np.zeros((8, 16, 2), dtype=int)
    with pack(d, "opaque") as z:
        for j in range(8):
            w = z[f"w{j}"]
            assert w.dtype == np.float64 and w.flags.c_contiguous
            for s, x in enumerate(z[f"x{j}"]):
                for mode in (0, 1):
                    rng = np.random.PCG64(
                        seed(
                            d,
                            ["query", "time"][mode],
                            TASKS[j // 2],
                            ARCH[j % 2],
                            s,
                            POL[p],
                            r,
                        )
                    )
                    c = rng.ctypes
                    counts[j, s, mode] = fn(
                        w.ctypes.data,
                        int(x),
                        j % 2,
                        p,
                        mode,
                        c.state,
                        c.next_uint64,
                        data[j, s, mode].ctypes.data,
                    )
    assert (counts[:, :, 0] == 696).all()
    np.savez_compressed(d / f"live{p}{r}.npz", events=data, counts=counts)


if __name__ == "__main__":
    start = time.monotonic()
    run(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
    print("live seconds", time.monotonic() - start, flush=True)
