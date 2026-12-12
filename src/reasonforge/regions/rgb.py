"""Local, train-only RGB arrays. Group labels are evaluator-only."""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn

from ..core import Record, array_id, digest


class Manifest(Record):
    dataset: Literal["pets", "cifar10", "waterbirds"]
    split: Literal["train"]
    origin: str
    license: str
    sha256: str


def load_rgb(path: Path, meta: Manifest) -> tuple:
    if (
        not meta.origin.strip()
        or not meta.license.strip()
        or digest(path.read_bytes()) != meta.sha256
    ):
        raise ValueError("provenance")
    with np.load(path, allow_pickle=False) as data:
        x, y, s, g = (data[k] for k in ("rgb", "label", "source", "group"))
    n = len(x)
    classes = 10 if meta.dataset == "cifar10" else 2
    if (
        x.shape != (n, 32, 32, 3)
        or x.dtype != np.uint8
        or any(a.shape != (n,) for a in [y, s, g])
        or y.dtype.kind not in "iu"
        or s.dtype.kind not in "iuU"
        or set(y.tolist()) != set(range(classes))
    ):
        raise ValueError("invalid RGB domain")
    if meta.dataset == "waterbirds" and (
        not np.isin(g, [0, 1]).all() or len(set(zip(y.tolist(), g.tolist()))) != 4
    ):
        raise ValueError("missing backgrounds")
    split = np.array([int(digest(str(i))[:8], 16) % 10 for i in s])
    seen: dict = {}
    for image, source in zip(x, s):
        if seen.setdefault(array_id(image), source) != source:
            raise ValueError("duplicate source content")
    ids = [
        np.flatnonzero(m) for m in (split < 6, (split >= 6) & (split < 8), split >= 8)
    ]
    if any(len(i) == 0 for i in ids):
        raise ValueError("empty split")
    return (
        torch.Tensor(x).permute(0, 3, 1, 2) / 255,
        torch.tensor(y, dtype=torch.long),
        ids,
        g,
    )


def rgb_model(classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.AvgPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.AvgPool2d(2),
        nn.Flatten(),
        nn.Linear(2048, classes),
    )
