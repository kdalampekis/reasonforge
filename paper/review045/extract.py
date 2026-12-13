"""Read-only extracts from the archived nomination logs. No classifier execution."""

import csv
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np

D = Path("artifacts/045")
T = Path("campaigns/045/tables")
P = Path(__file__).resolve().parent
digests = {
    s.split()[1]: s.split()[0] for s in (T / "raw.sha256").read_text().splitlines()
}


def load(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digests[str(path)]
    return np.load(path, allow_pickle=False)


def read(name):
    with (T / name).open() as f:
        return list(csv.DictReader(f))


def save(name, header, rows):
    with (P / name).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main():
    slots = read("slots.csv")
    first = next(r for r in slots if r["lost"] == "1")
    assert (first["block"], first["i"], first["task"]) == ("1", "101", "T3")
    x = int(first["x"])
    combos = [a for k in range(4) for a in combinations(range(16), k)]
    masks = np.array([sum(1 << b for b in a) for a in combos])
    inverse = np.full(65536, -1)
    inverse[masks] = np.arange(len(masks))
    with load(D / "confirm-1/private.npz") as meta:
        perm = meta["perm6"]
        assert int(meta["raw6"][-11]) == x
    logits = load(D / "confirm-1/margins.npy")[101]
    validity = load(D / "score-confirm-1/valid.npy")[101]
    save(
        "witness.csv",
        ["raw_mask", "model_mask", "margin", "valid"],
        [
            [sum(1 << int(perm[j]) for j in a), int(m), float(z), int(v)]
            for a, m, z, v in zip(combos, masks, logits, validity, strict=True)
        ],
    )
    # Both measures are functions of the same recorded prefixes.
    rows = []
    for b in range(1, 21):
        valid = load(D / f"score-confirm-{b}/valid.npy")
        clean = np.array([int(r["clean"]) for r in slots if int(r["block"]) == b])
        for rep in range(2):
            with load(D / f"confirm-{b}/live0{rep}.npz") as data:
                ev = data["events"].reshape(128, 2, 696, 6)[:, 0]
            idx = inverse[ev[:, :, 0]]
            assert (np.sort(idx, axis=1) == np.arange(1, 697)).all()
            accepted = ev[:, :, 1] & 4 != 0
            size = accepted.cumsum(1)
            assert np.array_equal(size, ev[:, :, 3])
            good = (accepted & np.take_along_axis(valid, idx, axis=1)).cumsum(
                1
            ) * clean[:, None]
            for k in [16, 64, 128, 256, 696]:
                for i in range(128):
                    rows.append(
                        [b, i, rep, k, int(size[i, k - 1]), int(good[i, k - 1])]
                    )
    save("prefixes.csv", ["block", "slot", "rep", "budget", "pool", "valid"], rows)


if __name__ == "__main__":
    main()
