import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/045")
ARCH = ["ReLU", "Tanh"]
TASKS = ["T0", "T1", "T2", "T3"]
POL = ["exact", "adaptive", "random", "informed"]
MASKS = np.array(
    [sum(1 << j for j in c) for k in range(4) for c in combinations(range(16), k)]
)


def hash64(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def seeds(phase, block):
    out = {}

    def add(t, a, s, p, r, key):
        name = "/".join(map(str, ("RF045", phase, block, t, a, s, p, r, key)))
        out[name] = hash64(name)

    for k in ("sources", "perm", "encoding", "errors", "batches"):
        add(0, 0, 0, 0, 0, k)
    for a in ARCH:
        add(0, a, 0, 0, 0, "init")
        for t in TASKS:
            for i in range(16):
                for r in range(2):
                    for p in POL:
                        for purpose in ("query", "time", "reuse", "draw"):
                            add(t, a, i, p, r, purpose)
    return out


def seed(d, key, t=0, a=0, s=0, p=0, r=0):
    phase, b = d.name.split("-")
    return hash64("/".join(map(str, ("RF045", phase, int(b), t, a, s, p, r, key))))


def partition():
    return np.array(
        sorted(
            range(1024),
            key=lambda i: hashlib.sha256(f"RF045/source/{i}".encode()).digest(),
        )
    )


def bits(x):
    return (np.asarray(x)[:, None] >> np.arange(16)) & 1


def truth(u, t):
    if t == "T1":
        return np.array([(int(v) & 15).bit_count() % 2 for v in u])
    a, b = (258, 520) if t == "T3" else (3, 12)
    return ((u & a == a) | (u & b == b)).astype(int)


def generate(d, t):
    phase, b = d.name.split("-")

    def rng(k):
        return np.random.default_rng(seed(d, k))

    start = (512 if phase == "dev" else 576) + 16 * (int(b) - 1)
    ids = partition()
    u = np.r_[rng("sources").choice(ids[:512], 4096), ids[start : start + 16]]
    y = truth(u, t)
    errors = rng("errors").random((len(u), 3))
    e = errors[:, :2] < 0.03
    if t == "T2":
        e[:, 1] = np.where(errors[:, 2] < 0.8, e[:, 0], e[:, 1])
    e[-16:] = False
    v = rng("encoding").integers(4, size=e.shape)
    c = np.where(e ^ y[:, None].astype(bool), 7 - v, v)
    raw = u + (c[:, 0] << 10) + (c[:, 1] << 13)
    if t == "T3":
        raw ^= ((raw & 3072 == 3072).astype(int) << 8) | (
            (raw & 12288 == 12288).astype(int) << 9
        )
    perm = rng("perm").permutation(16)
    x = bits(raw)[:, perm]
    return x, y, u, perm, raw, e


def pack(d, prefix):
    return np.load(d / (prefix + ".npz"), allow_pickle=False)


def write(path, record):
    with path.open("x") as f:
        json.dump(record, f)
