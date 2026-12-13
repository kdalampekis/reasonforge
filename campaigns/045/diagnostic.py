"""Post-lock, descriptive only. Decompose H3 using observed exact prefixes. No model calls."""

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from common import MASKS, ROOT

T = Path(__file__).parent / "tables"


def main():
    start = time.process_time()
    counts = np.zeros(4, int)
    times = np.zeros(4)
    rows = []
    idx = np.full(65536, -1)
    idx[MASKS] = np.arange(len(MASKS))
    for block in range(1, 21):
        d = ROOT / f"confirm-{block}"
        q = ROOT / f"score-confirm-{block}"
        valid = np.load(q / "valid.npy")
        scores = json.loads((q / "scores.json").read_text())
        tables = [
            json.loads(s)[1] for s in (d / "policies.jsonl").read_text().splitlines()
        ]
        for i, r in enumerate(scores):
            assert len(tables[i]) == 3
            # Flags stripped: same ordered candidates and same key select the same flip.
            flags = {m for g in tables[i] for m in g[1]}
            seq = [(m, m in flags) for m in MASKS if any(m in g[0] for g in tables[i])]
            stripped = [m for m, flag in seq]
            clean_transcript = np.load(d / "margins.npy", mmap_mode="r")[i] > 0
            assert stripped == MASKS[clean_transcript != clean_transcript[0]].tolist()
            assert len(stripped) == sum(r["F" + str(k)] for k in range(1, 4))
            if stripped:
                pick = int(
                    np.random.default_rng(45000 + block * 128 + i).integers(len(seq))
                )
                assert seq[pick][0] == stripped[pick]
            for k, g in enumerate(tables[i], 1):
                if r["task"] != "T3":
                    assert (
                        abs(r[f"base{k}"] - math.comb(6, k) / math.comb(16, k)) < 1e-12
                    )
                if g[0]:
                    assert (
                        abs(r["U" + str(k)] - np.mean(valid[i, idx[g[0]]]) * r["clean"])
                        < 1e-12
                    )
                if g[1]:
                    assert abs(sum(r[f"hypergeom{k}"]) - 1) < 1e-10
        for p in range(4):
            for rep in range(2):
                with np.load(d / f"live{p}{rep}.npz") as f:
                    a = f["events"].reshape(128, 2, 696, 6)
                    n = f["counts"].reshape(128, 2)
                    assert (n == 696).all()
                counts[p] += int((n + 1).sum())
                times[p] += a[:, :, -1, 5].sum() / 1e9
                if p:
                    continue
                for i, r in enumerate(scores):
                    ev = a[i, 0, :128]
                    pool = idx[ev[:, 0]]
                    allflips = pool[(ev[:, 1] & 1) > 0]
                    minima = pool[(ev[:, 1] & 4) > 0]

                    def rate(x, i=i, r=r, v=valid):
                        return float(v[i, x].mean()) if len(x) and r["clean"] else 0.0

                    rows.append(
                        [
                            block,
                            i,
                            rep,
                            r["task"],
                            r["arch"],
                            rate(minima),
                            rate(allflips),
                            r["adaptive128"],
                        ]
                    )
    with (T / "exploratory.csv").open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "block",
                "slot",
                "rep",
                "task",
                "arch",
                "certified",
                "same_prefix_all_flips",
                "adaptive_mean",
            ]
        )
        w.writerows(rows)
    for t in ["all", "T0", "T1", "T2", "T3"]:
        print(
            t, 16 * np.mean([v[-3:] for v in rows if t == "all" or v[3] == t], axis=0)
        )
    print(counts, times, time.process_time() - start)


if __name__ == "__main__":
    main()
