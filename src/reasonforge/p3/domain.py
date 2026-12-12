from dataclasses import dataclass

import numpy as np

from ..core import Table
from ..counterexamples import oracle
from ..data import World
from ..explain import certify, families, greedy


@dataclass(frozen=True)
class Reason:
    sample: int
    fixed: tuple[int, ...]
    label: int

    def mask(self, d: World) -> np.ndarray:
        rows = np.ones(len(d.X), bool)
        for i in self.fixed:
            rows &= d.X[:, i] == d.X[self.sample, i]
        return rows

    def holds(self, d: World, p: np.ndarray) -> bool:
        return bool(np.all(p[self.mask(d)] == self.label))


def reasons(
    d: World, p: np.ndarray, ids: list[int], complete: bool = False
) -> list[Reason]:
    if not ids or not all(d.split[i] == "repair" for i in ids):
        raise ValueError("discovery split")
    t = Table(d.X, p)
    out: list[Reason] = []
    for i in ids:
        if complete:
            if d.X.shape[1] != 12:
                raise ValueError("unsupported complete domain")
            fam = families(t, i)
            if not fam["complete"]:
                raise RuntimeError("incomplete")
            sets = fam["minimal"]
        else:
            sets = [greedy(t, i)]
        out.extend(Reason(i, s, int(p[i])) for s in sets)
    return out


def failures(d: World, p: np.ndarray, rs: list[Reason]) -> np.ndarray:
    t = Table(d.X, p)
    mask = np.zeros(len(p), bool)
    for r in rs:
        if d.split[r.sample] != "repair" or p[r.sample] != r.label:
            raise ValueError("reason provenance")
        certify(t, r.sample, r.fixed)
        mask |= r.mask(d)
    rows = np.flatnonzero(mask & (d.split == "repair"))
    return rows[d.y[rows] != p[rows]]


def groups(d: World) -> np.ndarray:
    ids = np.argsort(d.source, kind="stable")
    g = ids.reshape(len(np.unique(d.source)), -1)
    if not np.all(d.source[g] == d.source[g[:, 0], None]):
        raise ValueError("nonuniform world")
    return g


def mutable(d: World) -> tuple[int, ...]:
    g = groups(d)
    return tuple(np.flatnonzero((d.X[g[0]] != d.X[g[0, 0]]).any(0)).tolist())


def paired(d: World, p: np.ndarray, contrast: bool = False) -> np.ndarray:
    """Only validated repair-source flips. Closest endpoints minimize changed support."""
    g = groups(d)
    pairs = []
    for group in g[d.split[g[:, 0]] == "repair"]:
        y = d.y[group[0]]
        good = group[p[group] == y]
        bad = group[p[group] != y]
        if not len(good) or not len(bad):
            continue
        if contrast:
            for i in good:
                dist = (d.X[bad] != d.X[i]).sum(1)
                pairs.append([i, bad[dist.argmin()]])
        else:
            pairs.extend([good[k % len(good)], j] for k, j in enumerate(bad))
    out = np.asarray(pairs, int).reshape(-1, 2)
    for i in np.unique(out):
        if oracle(d.X[i]) != d.y[i]:
            raise ValueError("oracle mismatch")
    return out


def order_budget(
    ids: np.ndarray, source: np.ndarray, n: int, spread: bool, seed: int
) -> np.ndarray:
    if n < 1:
        raise ValueError("budget")
    rng = np.random.default_rng(seed)
    buckets = [
        rng.permutation(ids[source[ids] == s])
        for s in rng.permutation(np.unique(source[ids]))
    ]
    if not buckets:
        return np.empty(0, int)
    if not spread:
        return np.concatenate(buckets)[:n]
    return np.array(
        [b[k] for k in range(max(map(len, buckets))) for b in buckets if len(b) > k]
    )[:n]


def project(d: World, p: np.ndarray, required: np.ndarray) -> np.ndarray:
    """Minimum Hamming-distance classifier constant on every source fiber."""
    if not np.all(d.split[required] == "repair"):
        raise ValueError("leakage")
    g = groups(d)
    out = np.empty_like(p)
    out[g] = (2 * p[g].sum(1) > g.shape[1])[:, None]
    for j in required:
        out[d.source == d.source[j]] = d.y[j]
    return out


def dependence(d: World, p: np.ndarray, A: tuple[int, ...]) -> dict:
    """Count disagreeing unordered feasible pairs in each complement fiber."""
    if not set(A) <= set(mutable(d)):
        raise ValueError("unsupported mask")
    g = groups(d)
    keep = sorted(set(mutable(d)) - set(A))
    code = d.X[g[0]][:, keep] @ (1 << np.arange(len(keep)))
    block = g[:, np.argsort(code)].reshape(len(g), -1, 1 << len(A))
    if not np.all(
        np.delete(d.X[block], A, axis=-1) == np.delete(d.X[block[:, :, :1]], A, axis=-1)
    ):
        raise ValueError("non-Cartesian fiber")
    ones = p[block].sum(2)
    counts = (ones * (block.shape[-1] - ones)).sum(1)
    pair = None
    if counts.any():
        u, v = np.argwhere((ones > 0) & (ones < block.shape[-1]))[0]
        idx = block[u, v]
        pair = [int(idx[p[idx].argmin()]), int(idx[p[idx].argmax()])]
    return {
        "status": "REFUTED" if pair else "PROVED",
        "pair": pair,
        "pairs": int(counts.sum()),
        "sensitive": np.flatnonzero(counts).tolist(),
    }
