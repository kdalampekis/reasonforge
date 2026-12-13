"""Independent E28 verification using only files, no campaign imports."""

import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np


def forward(weights, points, j):
    z = points.astype(float)
    w = iter(weights)
    for dim in [96, 48, 24, 2] if j % 2 else [32, 16, 2]:
        z = z @ np.fromiter(w, float, z.shape[1] * dim).reshape(
            dim, -1
        ).T + np.fromiter(w, float, dim)
        if dim != 2:
            z = np.tanh(z) if j % 2 else z.clip(min=0)
    assert list(w) == []
    return z[:, 1] > z[:, 0]


def main(out):
    folder = out.name.split("-", 1)[1]
    root = out.parent
    a = root / folder
    b = root / ("score-" + folder)
    scores = json.loads((b / "scores.json").read_text())
    groups = [json.loads(x)[1] for x in (a / "policies.jsonl").read_text().splitlines()]
    snap = {}
    for line in (b / "snapshot.jsonl").read_text().splitlines():
        r = json.loads(line)
        snap[tuple(r[:4])] = r[4:]
    assert len(snap) == 128 * 8 * 6
    valid = np.load(b / "valid.npy")
    original = np.load(a / "margins.npy") > 0
    masks = np.array(
        [sum(2**j for j in c) for k in range(4) for c in combinations(range(16), k)]
    )
    sizes = np.array([int(x).bit_count() for x in masks])
    adjacency = (sizes[:, None] == sizes) & (
        np.bitwise_count(masks[:, None] ^ masks) == 2
    )
    subset = ((masks[:, None] & masks) == masks) & (sizes[:, None] > sizes)
    ids = np.full(65536, -1)
    ids[masks] = np.arange(len(masks))
    check = np.zeros((128, 4))
    minima = []
    decode = np.array(
        [((v & 3) == 3) * 256 + ((v & 12) == 12) * 512 for v in range(64)]
    )
    start = time.process_time()
    with np.load(a / "opaque.npz") as z, np.load(a / "private.npz") as private:
        for j in range(8):
            perm = private[f"perm{j}"]
            for s, x in enumerate(z[f"x{j}"]):
                i = j * 16 + s
                points = ((x ^ masks)[:, None] >> np.arange(16)) % 2
                pred = forward(z[f"w{j}"], points, j)
                assert np.array_equal(pred, original[i])
                raw = points @ (2**perm)
                u = raw % 1024
                if j >= 6:
                    u ^= decode[raw // 1024]
                label = [
                    int(
                        bool(
                            ((v >> (8 if j >= 6 else 0)) & 1 and v & 2)
                            or ((v >> (9 if j >= 6 else 2)) & 1 and v & 8)
                        )
                    )
                    if j // 2 != 1
                    else (int(v) % 16).bit_count() % 2
                    for v in u
                ]
                ok = pred[0] == label[0]
                assert scores[i]["u"] == u[0] and scores[i]["clean"] == ok
                v = (u == u[0]) & (np.array(label) == label[0])
                assert np.array_equal(v, valid[i])
                f = pred != pred[0]
                m = f & ~np.any(subset & f, axis=1)
                minima.append(m)
                support = (adjacency & f).sum(1)
                for k in range(1, 4):
                    h = f & (sizes == k)
                    small = m & (sizes == k)
                    stable = h & (support == support[h].max()) if h.any() else h
                    pools = (h, small, stable)
                    for col, pool in enumerate(pools):
                        assert masks[pool].tolist() == sorted(
                            groups[i][k - 1][col], key=lambda q: ids[q]
                        )
                    base, prop, info = [
                        np.mean(v[pool]) if ok and pool.any() else 0 for pool in pools
                    ]
                    check[i, :2] += np.array([prop - base, prop - info]) / 3
    elapsed = time.process_time() - start
    counts = 0
    for p in range(4):
        for r in (0, 1):
            with np.load(a / f"live{p}{r}.npz") as f:
                events = f["events"].reshape(128, 2, 696, 6)
                used = f["counts"].reshape(128, 2)
            for i in range(128):
                for mode in range(2):
                    n = int(used[i, mode])
                    counts += n + 1
                    ev = events[i, mode, :n].astype(int)
                    idx = ids[ev[:, 0]]
                    assert len(set(idx)) == n and idx.min() > 0
                    assert np.all(np.diff(ev[:, 4:], axis=0) >= 0)
                    assert np.all((ev[:, 1] >> 1 & 1) == original[i, 0])
                    flips = ev[:, 1] & 1 == 1
                    assert np.array_equal(flips, original[i, idx] ^ original[i, 0])
                    if p == 0:
                        assert np.all(np.diff(sizes[idx]) >= 0)
                        assert np.array_equal(minima[i][idx], ev[:, 1] & 4 != 0)
                    for k in [0] if mode else [128]:
                        end = int((ev[:, 4:].max(1) <= 50000000).sum()) if mode else k
                        used_n = n if mode else k
                        length, q, cpu, wall, checks, nt, y, _skip = snap[i, p, r, k]
                        assert [length, q, cpu, wall, checks] == [
                            end,
                            used_n,
                            *ev[used_n - 1, 4:],
                            ev[used_n - 1, 2],
                        ]
                        if p > 1:
                            continue
                        candidates = idx[:end][
                            minima[i][idx[:end]] if p == 0 else flips[:end]
                        ]
                        rate = (
                            valid[i, candidates].mean()
                            if len(candidates) and scores[i]["clean"]
                            else 0
                        )
                        assert nt == len(candidates) and abs(rate - y) < 1e-12
                        check[i, mode + 2] += rate * (0.5 if p == 0 else -0.5)
    assert (
        np.max(
            abs(
                check
                - np.array([[row[f"H{k}"] for k in range(1, 5)] for row in scores])
            )
        )
        < 1e-12
    )
    np.save(out / "verified.npy", check)
    print("PASS", counts, "live rows", elapsed, "shared replay CPU")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
