"""Post-fit Boolean audit. Indices are little-endian 12-bit assignments."""

import numpy as np

from ..core import bits


def bitset(v: np.ndarray) -> int:
    return int.from_bytes(np.packbits(v, bitorder="little").tobytes(), "little")


class Cubes:
    """Store sets of matching rows as arbitrary-length binary integers."""

    def __init__(self, p: np.ndarray):
        if p.shape != (4096,) or not np.isin(p, [0, 1]).all():
            raise ValueError("D0 only")
        self.p = p
        self.fixed = [(bitset(col == 0), bitset(col == 1)) for col in bits(12).T]
        self.opposite = [bitset(p == 1), bitset(p == 0)]
        self.cache: dict[int, int] = {}

    def reason(self, j: int) -> int:
        if j in self.cache:
            return self.cache[j]
        bad = self.opposite[self.p[j]]
        keep = 4095
        literals = [pair[(j >> i) & 1] for i, pair in enumerate(self.fixed)]
        suffix = [bad] * 13
        for i in reversed(range(12)):
            suffix[i] = suffix[i + 1] & literals[i]
        prefix = bad
        for i in range(12):
            if prefix & suffix[i + 1]:
                prefix &= literals[i]
            else:
                keep ^= 1 << i
        if prefix:
            raise RuntimeError("invalid cube")
        self.cache[j] = keep
        return keep


def partition(old: np.ndarray, new: np.ndarray, y: np.ndarray) -> np.ndarray:
    """0 retained correct, 1 corrupted, 2 improved, 3 retained defect."""
    if old.shape != new.shape or old.shape != y.shape:
        raise ValueError("mismatch")
    return 2 * (old != y) + (new != y).astype(int)


def explain_changes(
    before: Cubes, new: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, dict]:
    after = Cubes(new)
    category = partition(before.p, new, y)
    row = np.flatnonzero((category == 1) | (category == 2))
    pairs = np.array(
        [[j, before.reason(int(j)), after.reason(int(j))] for j in row], dtype=int
    ).reshape(-1, 3)
    report: dict = {}
    for k, label in enumerate(("stable", "corrupted", "improved", "retained")):
        report[label] = int((category == k).sum())
        if k in (1, 2):
            part = pairs[category[row] == k]
            report[label + "_code"] = [
                int(np.count_nonzero(part[:, i] & 1792)) for i in (1, 2)
            ]
    return pairs, report
