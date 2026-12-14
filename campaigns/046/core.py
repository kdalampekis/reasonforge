import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np

root = Path("artifacts/046")
masks = np.array(
    [sum(1 << j for j in c) for k in range(4) for c in combinations(range(16), k)]
)
ids = np.full(65536, -1)
ids[masks] = np.arange(697)
size = np.bitwise_count(masks)
orders = ["C", "R", "AD", "AD1", "AD2"]
arms = ["CM-S", "CA-S", "CM-U", "AD-S", "CA-D"]
caps = [0, 50000, 200000, 500000]


def source(b, name):
    p = Path(f"artifacts/045/dev-{b}") / name
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert f"{h} {p}" in Path("campaigns/046/inputs.sha256").read_text().splitlines()
    return np.load(p)


def rng(b, i, r, order, key):
    text = f"RF046/B/{b}/T{i // 32}/{['ReLU', 'Tanh'][i // 16 % 2]}/{i % 16}/{order}/{r}/{key}"
    return np.random.default_rng(
        int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    )


def live(d):
    with np.load(d / "events.npz") as z:
        data = z["data"]
        n = z["length"]
    with np.load(root / f"fixed-{d.name[-1]}/events.npz") as z:
        data[:, :, 5:10] = z["data"][:, :, 5:10]
        n[:, :, 5:10] = z["length"][:, :, 5:10]
    return lambda i, r, j: data[i, r, j, : n[i, r, j]]
