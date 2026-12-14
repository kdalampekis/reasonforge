"""Independent finite checks from saved tensors. No training or parameter selection."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from transfer.summary import load, save


def forward(file, V, arch):
    state = torch.load(file, weights_only=True, map_location="cpu")
    for i in range(2 if arch else 3):
        V = V @ state[f"{2 * i}.weight"].numpy().T + state[f"{2 * i}.bias"].numpy()
        if i == 0 or (not arch and i == 1):
            V = np.tanh(V) if arch else V.clip(min=0)
    return V.ravel()


def tabulate(delta):
    # All candidate fixed sets via explicit opposition on disagreement masks
    feasible = ~delta
    for i in range(8):
        cols = np.flatnonzero(np.arange(256) & (1 << i))
        feasible[:, cols] &= feasible[:, cols ^ (1 << i)]
    return feasible


def check_families(fam, x, p):
    q = np.arange(256)
    changed = p[(x[:, None] ^ q)] != p[x, None]
    ok = tabulate(changed)[:, ::-1]
    minimal = ok.copy()
    minimal_flip = ~ok[:, ::-1]
    least = minimal_flip.copy()
    for i in range(8):
        j = q[q & (1 << i) != 0]
        minimal[:, j] &= ~ok[:, j ^ (1 << i)]
        least[:, j] &= ~minimal_flip[:, j ^ (1 << i)]
    for i, (s, n) in enumerate(fam):
        assert s == np.flatnonzero(minimal[i]).tolist()
        assert n == np.flatnonzero(least[i]).tolist()
        assert all(changed[i, k] for k in n)


def check(root, out, width):
    rows = []
    tags: dict = {}
    counts: Counter = Counter()
    for d in sorted(root.iterdir()):
        seed, t, arch = map(int, d.name.split("-"))
        a = dict(np.load(d / "inputs.npz"))
        z = dict(np.load(d / "eval.npz"))
        tags.setdefault(seed, a["tags"].tolist())
        assert tags[seed] == a["tags"].tolist()
        x, y = a["x"], a["y"]
        assert not set(a["ids"] >> 8) & set(z["ids"] >> 8)
        ids = np.r_[a["ids"], z["ids"]]
        V = ((ids[:, None] // (2 ** np.arange(width))) % 2).astype(float)
        c, b, u, v = V[:, :4].astype(bool).T
        truth = np.where(c, b != v, u) if width == 16 else ((c & b) | (u & v))
        assert np.array_equal(truth, np.r_[y, z["labels"]])
        ev = load(d, "evidence")
        stats = load(d, "changes")
        valid = []
        invalid = []
        errors = []
        for j, r, bad, n in ev["terms"]:
            Q = np.arange(256) ^ (x[j] // 256 * 256)
            region = Q[((Q ^ x[j]) & r) == 0]
            assert len(region) == n
            before = a["z"][x[j]] > 0
            assert ((a["z"][region] > 0) == before).all()
            wrong = region[y[region] != before]
            assert len(wrong) == bad
            if len(wrong):
                invalid.append(region)
                errors.append(wrong)
            else:
                valid.append(region)
        counts["valid"] += len(valid)
        counts["invalid"] += len(invalid)
        if width == 16:
            alt = (
                load(d, "shuffle_bins")
                if (d / "shuffle_bins.json").exists()
                else load(root.parent / "restored", d.name)
            )
            assert Counter(i for group in valid for i in group) == Counter(
                i for group in alt for i in group
            )
            for left, right in zip(valid, alt, strict=True):
                assert list(y[left]) == list(y[right])
                counts["unchanged"] += int(sorted(left) == sorted(right))
        for name, summary in load(d, "scores").items():
            raw = forward(d / (name + ".pt"), V, arch)
            assert np.isfinite(raw).all()
            pred = raw[: len(y)] > 0
            test = raw[len(y) :] > 0
            assert (
                np.array_equal(test, z[name] > 0)
                and np.mean(test == z["labels"]) == summary[0]
            )
            if name == "parent":
                assert np.array_equal(pred, a["z"] > 0)
            fam = ev["family"] if name == "parent" else load(d, name)
            check_families(fam, x, pred)
            counts["models"] += 1
            counts["families"] += len(fam)
            correct = pred == y
            lengths = [len(reg) for reg in (valid, invalid)]

            def score(groups, correct=correct):
                if not groups:
                    return 0
                starts = np.cumsum([0, *[len(a) for a in groups[:-1]]])
                return int(
                    np.logical_and.reduceat(
                        correct[np.concatenate(groups)], starts
                    ).sum()
                )

            keep, fix, entire = map(score, (valid, errors, invalid))
            if name != "parent":
                assert keep == stats[name]["preserved"] and fix == stats[name]["fixed"]
            rows.append([seed, t, arch, name, *lengths, keep, fix, entire])
    if width == 16:
        assert len({i for v in tags.values() for i in v}) == 160
    save(
        out,
        "proofs",
        "seed task arch arm valid invalid kept oldErrorsFixed fullRegionFixed",
        rows,
    )
    print(counts)


if __name__ == "__main__":
    check(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
