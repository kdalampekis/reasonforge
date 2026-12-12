"""Exact synthesis at the all-ones input by maximal false assignments."""

from pathlib import Path

import numpy as np
from decision_audit import changes

from reasonforge.core import Table, bits
from reasonforge.data import world
from reasonforge.experiment import metrics
from reasonforge.explain import families
from reasonforge.memory import atomic, lock
from reasonforge.p3.changes import Cubes


def align(p: np.ndarray, terms: list[tuple[int, ...]]) -> np.ndarray:
    n = len(p).bit_length() - 1
    X = bits(n)
    if len(X) != len(p) or not terms or any(not set(s) <= set(range(n)) for s in terms):
        raise ValueError("cube")
    forced = np.logical_or.reduce([X[:, s].all(1) for s in terms])
    maximal = ~forced
    for i in range(n):
        maximal &= (X[:, i] == 1) | forced[np.arange(len(X)) | (1 << i)]
    q = p.copy()
    q[forced] = 1
    q[maximal] = 0
    return q


def main() -> None:
    d = world("D0")
    root = Path("artifacts/align_v1")
    with lock(root):
        for seed in (11, 23, 37, 53, 71):
            old = np.load(f"artifacts/strategies_v1/D0_{seed}/base.npy")
            idx = np.load(f"artifacts/pilot_v1/D0_planted_{seed}/splits.npz")
            sets = {k: idx[k] for k in ("iid", "independent", "reverse")}
            a = (d.X[:, 0] & d.X[:, 1]) == 1
            b = (d.X[:, 0] | d.X[:, 2]) == 0
            partial = old.copy()
            partial[a] = 1
            partial[b] = 0
            terms: list[tuple[int, ...]] = [(0, 1), (2, 3)]
            for arm, p in [("partial", partial), ("aligned", align(old, terms))]:
                key = f"{arm}_{seed}"
                if (root / (key + ".json")).exists():
                    continue
                t = Table(d.X, p)
                fam = families(t, 4095)
                assert fam["complete"]
                if arm == "aligned":
                    assert fam["minimal"] == terms
                else:
                    assert np.all(p[a]) and not np.any(p[b])
                delta = changes(key, Cubes(old), p, d.y)
                atomic(
                    root / (key + ".json"),
                    {
                        "seed": seed,
                        "task": arm,
                        "table": t.id,
                        "family": fam,
                        "changes": delta,
                        "metrics": metrics(d, p, sets, old),
                    },
                )
                print(
                    key,
                    len(fam["minimal"]),
                    delta["improved"],
                    delta["corrupted"],
                    delta["retained"],
                )


if __name__ == "__main__":
    main()
