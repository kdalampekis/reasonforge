import json
import time
from pathlib import Path

import numpy as np
import z3

from acquisition.core import members, primes
from conflicts.prior import save
from learning.formal import closure, minimal
from openworld.world import ARMS, ROOT, H, targets

OUT = Path("conflicts")


def masks(err):
    return err.astype(int) @ (1 << np.arange(err.shape[1]))


def terms(err):
    # Independently count compatible hypotheses for all selectors via subset sums.
    n = err.shape[1]
    size = 1 << n
    e = masks(err)
    counts = np.bincount(e, minlength=size)
    for j in range(n):
        a = counts.reshape(-1, 2, 1 << j)
        a[:, 1] += a[:, 0]
    rejected = counts[::-1] == 0
    mus = minimal(rejected)
    mcs = minimal(~rejected[::-1])
    assert np.array_equal(closure(np.isin(np.arange(size), mus)), rejected)
    return mus, mcs


def marco(err):
    n = err.shape[1]
    e = list(map(int, masks(err)))
    full = (1 << n) - 1
    s = z3.Bools(" ".join("s" + str(i) for i in range(n)))
    solver = z3.Solver()
    conflicts = []
    deletions = []

    def sat(mask):
        return any(not mask & a for a in e)

    while True:
        result = solver.check()
        if result == z3.unsat:
            break
        assert result == z3.sat
        model = solver.model()
        seed = sum(1 << i for i, t in enumerate(s) if z3.is_true(model[t]))
        if sat(seed):
            for i in range(n):
                if sat(seed | (1 << i)):
                    seed |= 1 << i
            deletions.append(full ^ seed)
            solver.add(z3.Or(*[v for i, v in enumerate(s) if not seed >> i & 1]))
        else:
            for i in range(n):
                if not sat(seed & ~(1 << i)):
                    seed &= ~(1 << i)
            conflicts.append(seed)
            solver.add(z3.Or(*[~v for i, v in enumerate(s) if seed >> i & 1]))
    return sorted(conflicts), sorted(deletions)


def prove(err, mus, mcs):
    n = err.shape[1]
    s = z3.BitVec("selectors", n)
    solver = z3.Solver()
    raw = z3.And(*[(s & int(m)) != 0 for m in np.unique(masks(err))])
    dnf = z3.Or(*[(s & m) == m for m in mus])
    reduced = z3.And(*[(s & m) != 0 for m in mcs])
    solver.add(z3.Or(raw != dnf, raw != reduced))
    assert solver.check() == z3.unsat


def extract(err):
    mus, mcs = terms(err)
    assert (mus, mcs) == marco(err)
    prove(err, mus, mcs)
    e = masks(err)
    k = min(map(int.bit_count, mus), default=None)
    return {
        "mus": mus,
        "minimum": [m for m in mus if m.bit_count() == k],
        "mcs": mcs,
        "alternatives": {m: np.flatnonzero(e == m).tolist() for m in mcs},
    }


def main():
    rows = []
    archive = {}
    for seed, kind, y, _, _ in targets():
        for arm in ARMS:
            with np.load(ROOT / str(seed) / (arm + ".npz")) as data:
                u = data["u"]
                z = data["z"][-1] > 0
            assert np.array_equal(z[:32], z[32:])
            start = time.perf_counter()
            b = extract(H[:, u] != y[u])
            sec = time.perf_counter() - start
            p = primes(z)
            bad = [r.tolist() for r in p if (y[members(r, u)] != r[2]).any()]
            assert bool(bad) == bool((z[u] != y[u]).any())
            archive[str(seed) + "/" + arm] = dict(
                **b, u=u.tolist(), labels=y[u].tolist(), neural=p.tolist(), refuted=bad
            )
            rows.append(
                {
                    "seed": seed,
                    "kind": kind,
                    "arm": arm,
                    "mus": len(b["mus"]),
                    "minimum": b["minimum"][0].bit_count() if b["mus"] else "",
                    "ties": len(b["minimum"]),
                    "mcs": len(b["mcs"]),
                    "neuralWrong": int(bool(bad)),
                    "primes": len(p),
                    "bad": len(bad),
                    "seconds": sec,
                }
            )
        if seed % 20 == 0:
            print(seed, flush=True)
    with (OUT / "proofs.json").open("x") as f:
        json.dump(archive, f)
    save("exact", rows)


if __name__ == "__main__":
    main()
