from dataclasses import dataclass

import numpy as np

from .core import array_id, bits


def truth(X: np.ndarray) -> np.ndarray:
    return X[:, 0] * X[:, 1] | X[:, 2] * X[:, 3]


def fixture(X: np.ndarray) -> np.ndarray:
    return truth(X) | X[:, 8:11].prod(1)


def bars() -> np.ndarray:
    out = []
    for h in (1, 2):
        for w in range(2 * h + 1, 7):
            for i in range(1, 8 - h):
                for j in range(1, 8 - w):
                    a = np.zeros((8, 8), int)
                    a[i : i + h, j : j + w] = 1
                    out.extend([a.flatten(), a.T.flatten()])
    return np.stack(out)


@dataclass
class World:
    X: np.ndarray
    y: np.ndarray
    source: np.ndarray
    split: np.ndarray
    mask: tuple[int, ...]
    codes: np.ndarray

    def draw(self, part: str, n: int, rho: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        y = np.arange(n) % 2
        code = (
            rng.integers(1, 8, n)
            if self.X.shape[1] == 12 and rho >= 0
            else np.full(n, 7)
        )
        if rho < 0:
            code = rng.integers(8, size=n)
        else:
            code = np.where(rng.random(n) < rho, 0, code)
        code = code ^ (7 * y)
        idx = np.empty(n, int)
        for c in range(2):
            for k in range(8):
                m = (y == c) & (code == k)
                if m.any():
                    pool = np.flatnonzero(
                        (self.split == part) & (self.y == c) & (self.codes == k)
                    )
                    idx[m] = rng.choice(pool, m.sum())
        return idx[rng.permutation(n)]

    def manifest(self) -> dict:
        return {
            "domain": array_id(self.X),
            "rows": len(self.X),
            "generator": "offline-v1",
            "split_hash": array_id(self.split),
            "sources": {
                p: np.unique(self.source[self.split == p]).tolist()
                for p in ("train", "repair", "dev")
            },
        }


def world(name: str, seed: int = 101) -> World:
    if name == "D0":
        X = bits(12)
        y = truth(X)
        mask = (8, 9, 10)
        src = np.arange(len(X)) % 256
    elif name == "D1":
        base = bars()
        src = np.repeat(np.arange(len(base)), 64)
        X = base[src]
        mask = (2, 31, 57)
        X[:, [*mask, 5, 16, 61]] = np.tile(bits(6), (len(base), 1))
        y = src % 2
    else:
        raise ValueError(name)
    rng = np.random.default_rng(seed)
    split = np.full(len(X), "sealed", dtype="U6")
    for c in (0, 1):
        ids = rng.permutation(np.unique(src[y == c]))
        for part, group in zip(
            ("train", "repair", "dev"),
            np.split(ids, (len(ids) // 2, 7 * len(ids) // 10, 9 * len(ids) // 10)),
        ):
            split[np.isin(src, group)] = part
    return World(X, y, src, split, mask, X[:, mask] @ np.array([1, 2, 4]))
