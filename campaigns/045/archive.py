import csv
import hashlib
import subprocess
import sys
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
with zipfile.ZipFile("paper/reproduction.zip") as f:
    f.extractall(d)


def check():
    for line in (d / "SHA256SUMS").read_text().splitlines():
        h, n = line.split()
        assert hashlib.sha256((d / n).read_bytes()).hexdigest() == h


check()
for n in ["audit", "sizes", "statistics", "seeds"]:
    (d / (n + ".csv")).unlink()
subprocess.run([sys.executable, "-I", "replay.py"], cwd=d, check=True)
check()
# Direct independent raw assignment materialization for the historical lattice.
with np.load(d / "parents.npz") as data:
    masks = np.array(
        [
            sum(1 << j for j in subset)
            for k in range(4)
            for subset in combinations(range(14), k)
        ]
    )
    ref = list(csv.DictReader((d / "sizes.csv").open()))
    tables = []
    for i, r in enumerate(csv.DictReader((d / "audit.csv").open())):
        seed, arch, x = r["seed"], r["arch"], int(r["source"])
        perm = data[seed + "/perm"]
        raw = ((masks[:, None] >> np.arange(14)) & 1) @ (1 << perm)
        z = ((x ^ raw)[:, None] >> perm) & 1
        for j in range(4 if arch == "deep" else 3):
            key = f"{seed}/{arch}/{2 * j}."
            w, b = (
                np.rint(data[key + suffix] * 256).astype("int64")
                for suffix in ["weight", "bias"]
            )
            z = np.maximum(z, 0) @ w.T + b * 256**j
        pred = z.argmax(1)
        v = (raw & 255) == 0
        for k in range(3):
            a = ref[3 * i + k]
            f = (pred != pred[0]) & np.array(
                [int(m).bit_count() == k + 1 for m in masks]
            )
            assert (f.sum(), (f & v).sum()) == (int(a["F"]), int(a["valid_F"]))
        tables.append([pred, v, raw])
    np.savez_compressed(d / "census.npz", tables=tables, masks=masks)
print("charged rows", 2 * 640 * 470 + 40 * 800)
