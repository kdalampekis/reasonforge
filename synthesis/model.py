"""Mask convention throughout is 1 = cut. Native solvers never see oracle frontiers."""

import csv
import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import torch

from internal.domain import ROOT as OLD
from transfer.engine import bits, net, replay

OUT = Path("synthesis")
ROOT = Path("artifacts/lr06")
SCALE = 2**36


def save(name, rows):
    with (OUT / f"{name}.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def native():
    ROOT.mkdir(exist_ok=True)
    file = ROOT / "binary.so"
    if not file.exists():
        subprocess.run(
            [
                "clang++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(OUT / "binary.cpp"),
                "-o",
                str(file),
            ],
            check=True,
        )
    f = ct.CDLL(str(file.absolute())).solve
    f.argtypes = [ct.c_int, *([ct.c_void_p] * 5), ct.c_int]
    f.restype = ct.c_int

    def run(a, err=None):
        assert (
            a.dtype == np.int64
            and a.ndim == 2
            and a.shape[1] == 17
            and a.flags.c_contiguous
        )
        n = len(a)
        e = np.ascontiguousarray(
            err if err is not None else np.zeros(n), dtype=np.int32
        )
        assert e.shape == (n,)
        b = np.full(n + 1, -1, np.int32)
        m = b.copy()
        stats = np.zeros(3, np.int32)
        mask = f(
            n,
            a.ctypes.data,
            e.ctypes.data,
            b.ctypes.data,
            m.ctypes.data,
            stats.ctypes.data,
            int(err is None),
        )
        assert mask != -2
        return mask, b, m, stats

    return run


def tables(H, w, b, y):
    a = H * w
    assert np.isfinite(a).all() and np.isfinite(b)
    bound = (abs(b) + abs(a).sum(1)).max()
    assert bound < 1e5
    terms = np.rint(a * SCALE).astype(np.int64)
    signs = 2 * y.astype(np.int64) - 1
    base = terms.sum(1) + round(b * SCALE)
    return np.ascontiguousarray(
        np.column_stack([base * signs - y, -terms * signs[:, None]])
    ), bound


def load(seed):
    src = OLD / str(seed)
    data = np.load(src / "domain.npz")
    model = net(17, 0)
    model.load_state_dict(torch.load(src / "parent.pt", weights_only=True))
    X = bits(data["q"], 17)
    z, H = replay(model, X)
    assert np.array_equal(z, data["z"]) and np.array_equal(H, data["h"])
    w = model[-1].weight.detach().numpy()[0]
    b = model[-1].bias.item()
    y = data["y"]
    A, bound = tables(H, w, b, y)
    sep = float(np.load(src / "frontier.npz")["smallestAbs"])
    assert sep > 17 / SCALE + 100 * np.finfo(float).eps * bound
    assert np.array_equal(A[:, 0] < 0, (z > 0) != y)
    return model, X, y, A


def decisions(A, mask, y):
    cut = (int(mask) >> np.arange(16)) & 1
    return (A[:, 0] + A[:, 1:] @ cut < 0) ^ y.astype(bool)


def replay_mask(m, X, y, A, j):
    w = m[-1].weight
    with torch.no_grad():
        old = w.clone()
        w[:, ((j >> np.arange(16)) & 1) == 1] = 0
        p = replay(m, X)[0] > 0
        w.copy_(old)
    assert np.array_equal(decisions(A, j, y), p)
    return p
