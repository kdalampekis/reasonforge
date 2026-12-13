import ctypes as ct
import inspect

import numpy as np
from census import forward, layers
from common import MASKS, ROOT, bits, partition
from full import lattice, score

ids = partition()
assert len(set(ids)) == 1024 and not set(ids[512:576]) & set(ids[576:896])
assert len(MASKS) == len(set(MASKS)) == 697
assert "valid" not in inspect.signature(lattice).parameters
for flags in range(128):
    f = {i + 1 for i in range(7) if flags >> i & 1}
    pred = [int(m in f) for m in range(8)]
    g, h = lattice(range(8), pred, 3)
    assert set.union(set(), *(set(r[1]) for r in g)) == {
        x for x in f if all(x & m != m for m in f - {x})
    }
    for valid in [set(), {1, 2, 3}, {3, 4, 7}]:
        o = score(g, valid, True, 3)
        assert o["Mmin"] <= o["exists"]
lib = ct.CDLL(str(ROOT / "cold.dylib"))
fn = lib.run
ptr = ct.c_void_p
fn.argtypes = [ptr, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ptr, ptr, ptr]
for wide, n in enumerate(
    [16 * 32 + 32 + 32 * 16 + 16 + 34, 16 * 96 + 96 + 96 * 48 + 48 + 48 * 24 + 24 + 50]
):
    w = np.random.default_rng(0).normal(size=n)
    for p in range(4):
        events = np.zeros((696, 6), dtype=np.uint32)
        rng = np.random.PCG64(22)
        c = rng.ctypes
        assert (
            fn(
                w.ctypes.data,
                16,
                wide,
                p,
                0,
                c.state,
                c.next_uint64,
                events.ctypes.data,
            )
            == 696
        )
        assert set(events[:, 0]) == set(MASKS[1:])
        assert (np.diff(events[:, 4:].astype(int), axis=0) >= 0).all()
        net = layers(w, wide)
        y = np.array(
            [forward(row, net, wide) > 0 for row in bits(np.r_[0, events[:, 0]] ^ 16)]
        )
        assert (events[:, 1] & 1 == y[1:] ^ y[0]).all()
print("PASS: exhaustive subset, transcript, disjointness and cold engine checks")
