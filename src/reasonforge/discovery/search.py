from itertools import combinations

import numpy as np


def edits(n: int, radius: int) -> np.ndarray:
    return np.array(
        [
            sum(1 << i for i in s)
            for k in range(radius + 1)
            for s in combinations(range(n), k)
        ],
        dtype=int,
    )


def explain(masks: np.ndarray, flipped: np.ndarray, n: int) -> tuple[int, list[int]]:
    """Dual hitting set and minimal flip supports relative to a finite ball."""
    if masks[0] != 0 or flipped[0] or len(masks) != len(flipped):
        raise ValueError("invalid center")
    bad = masks[flipped]
    keep = (1 << n) - 1
    for i in range(n):
        test = keep ^ (1 << i)
        if np.all(bad & test):
            keep = test
    minimal: list[int] = []
    for x in sorted(map(int, bad), key=int.bit_count):
        if not any(x & m == m for m in minimal):
            minimal.append(x)
    return keep, minimal


def order(
    method: str,
    masks: np.ndarray,
    z: np.ndarray,
    n: int,
    seed: int,
    valid: np.ndarray | None = None,
) -> tuple[list, list]:
    if (method == "oracle") != (valid is not None):
        raise ValueError("privileged masks")
    rng = np.random.default_rng(seed)
    orders = []
    certificates = []
    for i, row in enumerate(z):
        signed = (row[:, 1] - row[:, 0]) * (1 if row[0, 1] > row[0, 0] else -1)
        flip = row.argmax(1) != row[0].argmax()
        occlusion = np.array(
            [
                sum(int(signed[0] - signed[k + 1]) for k in range(n) if m >> k & 1)
                for m in masks
            ]
        )
        if method in ("formal", "hybrid"):
            keep, minimal = explain(masks, flip, n)
            certificates.append([keep, minimal])
            primary = np.isin(masks, minimal)
            tie = (
                -occlusion
                if method == "hybrid"
                else np.array([int(m).bit_count() for m in masks])
            )
            idx = np.lexsort((rng.random(len(row)), tie, ~flip, ~primary))
        elif method == "flip_random":
            idx = np.lexsort((rng.random(len(row)), ~flip))
        elif method == "random":
            idx = rng.permutation(len(row))
        elif method == "uncertainty":
            idx = np.argsort(abs(signed), kind="stable")
        elif method == "occlusion":
            idx = np.argsort(-occlusion, kind="stable")
        elif method in ("failure", "adaptive"):
            idx = np.argsort(signed, kind="stable")
        elif method == "oracle" and valid is not None:
            idx = np.lexsort((signed, ~valid[i]))
        else:
            raise ValueError(method)
        orders.append(idx[idx != 0].tolist())
    return orders, certificates
