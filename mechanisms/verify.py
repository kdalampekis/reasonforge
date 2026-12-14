import hashlib
import sys

import numpy as np
import torch

from mechanisms.analysis import read
from mechanisms.design import OUT, ROOT, I
from mechanisms.experiment import net
from reuse.core import forward


def direct():
    digits = (np.arange(3**9)[:, None] // (3 ** np.arange(9))) % 3
    masks = (digits < 2) @ (1 << np.arange(9))
    anchor = (digits == 1) @ (1 << np.arange(9))
    packed = np.packbits((I[None, :] & masks[:, None]) == anchor[:, None], axis=1).view(
        np.uint64
    )
    parent = (2 - digits) * (3 ** np.arange(9)) + np.arange(len(digits))[:, None]

    def check(p, q):
        z = np.packbits(p).view(np.uint64)
        pure = ~((packed & z).any(1) & (packed & ~z).any(1))
        rows = np.flatnonzero(pure)
        idx = rows[((digits[rows] == 2) | ~pure[parent[rows]]).all(1)]
        assert len(q) == len(idx)
        assert set(map(tuple, q)) == set(
            zip(masks[idx], anchor[idx], p[anchor[idx]], strict=True)
        )

    return check


def main():
    files = sorted([*ROOT.rglob("*.pt"), *ROOT.rglob("*.npz"), *OUT.glob("*.csv")])
    digest = "".join(
        hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p) + "\n" for p in files
    )
    dest = OUT / "manifest.sha256"
    if "--record" not in sys.argv:
        assert dest.read_text() == digest
    check = direct()
    seen = set()
    for prefix, total in [("", 800), ("timing_", 720)]:
        scores = read(prefix + "scores")
        assert len(scores) == total
        for seed in np.unique(scores["seed"]):
            d = ROOT / str(seed)
            with np.load(d / "task.npz") as data:
                y = data["y"]
                check(y, data["truth"])
                seen.add(y.tobytes())
                X = torch.tensor(data["x"] * 2 - 1, dtype=torch.double)
                for r in scores[scores["seed"] == seed]:
                    base = d / str(r["budget"])
                    arm = r["arm"]
                    v = np.setdiff1d(np.arange(256), data["tr"][: r["budget"]] % 256)
                    m = net(int(seed))
                    with np.load(base / (arm + ".npz")) as f:
                        for t, p in zip([30, 60], f["pred"], strict=True):
                            m.load_state_dict(
                                torch.load(base / f"{arm}{t}.pt", weights_only=True)
                            )
                            with torch.no_grad():
                                assert np.array_equal(p, forward(m, X)[2].numpy() > 0)
                        check(p, f["primes"])
                        err = (p != y).reshape(2, 256)
                        a = 0.5 * sum(
                            (
                                9 * err[1 - i, v[y[v] == i]].mean()
                                + err[i, v[y[v] == i]].mean()
                            )
                            / 10
                            for i in [0, 1]
                        )
                        assert np.isclose(a, r["strong"])
    if "--record" in sys.argv:
        with dest.open("x") as f:
            f.write(digest)
    print(len(files), "hashes", len(seen), "distinct target tables")


if __name__ == "__main__":
    main()
