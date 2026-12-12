import numpy as np

from .core import Table
from .data import World, truth


def oracle(z: np.ndarray) -> int:
    if len(z) == 12:
        return int(truth(z[None])[0])
    a = z.reshape(8, 8)[1:-1, 1:-1]
    i, j = np.nonzero(a)
    if (
        not len(i)
        or (np.ptp(i) + 1) * (np.ptp(j) + 1) != a.sum()
        or np.ptp(i) == np.ptp(j)
    ):
        raise ValueError("bad geometry")
    return int(np.ptp(i) > np.ptp(j))


def validate(d: World, t: Table, i: int, z: np.ndarray) -> int | None:
    if d.split[i] != "repair" or not np.isin(z, [0, 1]).all():
        return None
    j = t.index.get(z.astype(int).tobytes())
    if (
        j is None
        or d.split[j] != "repair"
        or d.source[j] != d.source[i]
        or oracle(z) != d.y[i]
        or d.y[i] != d.y[j]
    ):
        return None
    return j


def edits(
    d: World, t: Table, j: int, S: tuple[int, ...], pool: np.ndarray, seed: int
) -> dict:
    x = t.X[j]
    c = int(t.y[j])
    if t.check(x, S, c).status != "PROVED":
        raise ValueError("unverified")
    rng = np.random.default_rng(seed)
    out: dict[str, list] = {k: [] for k in ("I2", "I3", "I4", "failed")}
    seen: set[int] = set()
    for row in pool:
        i = int(row)
        if d.split[i] != "repair":
            raise ValueError("split")
        if d.y[i] == c:
            continue
        z = d.X[i].copy()
        z[list(S)] = x[list(S)]
        k = validate(d, t, i, z)
        if k is None or k == i or k in seen:
            out["failed"].append([i, "invalid" if k is None else "unchanged/duplicate"])
            continue
        if t.y[k] != c or not np.array_equal(z[list(S)], x[list(S)]):
            raise RuntimeError("replay")
        group = np.flatnonzero(d.source == d.source[i])
        dist = np.count_nonzero(d.X[group] != d.X[i], axis=1)
        random = int(rng.choice(group[dist == np.count_nonzero(z != d.X[i])]))
        mutable = np.any(d.X[group] != z, axis=0)
        changed = z.copy()
        changed[list(S)] ^= mutable[list(S)].astype(int)
        alt = validate(d, t, k, changed)
        if alt is None or alt == k or validate(d, t, i, d.X[random]) != random:
            raise RuntimeError("invalid edit")
        seen.add(k)
        for name, pair in zip(("I2", "I3", "I4"), ([i, random], [i, k], [k, alt])):
            out[name].append(pair)
        if len(seen) == 100:
            break
    return out
