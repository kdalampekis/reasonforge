"""Post-commit semantic scoring. No search or model access."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from common import ARCH, MASKS, POL, ROOT, TASKS, pack, seed, truth
from full import score

INDEX = np.zeros(65536, int)
INDEX[MASKS] = np.arange(697)
FACES = np.zeros((697, 3), int)
for i, x in enumerate(MASKS):
    vals = [int(x) ^ 1 << j for j in range(16) if x >> j & 1]
    FACES[i] = [int(INDEX[v]) + 1 for v in vals] + [0] * (3 - len(vals))


def candidates(ev, n, p):
    rows = ev[:n]
    hit = rows[:, 1] & 1 != 0
    idx = INDEX[rows[:, 0]]
    if p == 0:
        pool = idx[rows[:, 1] & 4 != 0]
    elif p == 3 and hit.any():
        faces = FACES[idx[hit]]
        seen = np.bincount(FACES[idx].ravel(), minlength=698)
        yes = np.bincount(faces.ravel(), minlength=698)
        seen[0] = yes[0] = 1
        num = (yes[faces] - 1).sum(1)
        den = (seen[faces] - 1).sum(1)
        ratio = num / np.maximum(den, 1)
        pool = idx[hit][ratio == ratio.max()]
    else:
        pool = idx[hit]
    if n:
        assert len(pool) == rows[-1, 3], (p, n, len(pool), rows[-1])
    return pool


def semantic(raw, t):
    u = raw & 1023
    if t == "T3":
        u ^= ((raw >> 10 & 3) == 3).astype(int) * 256
        u ^= ((raw >> 12 & 3) == 3).astype(int) * 512
    return u


def main(out):
    d = ROOT / out.name.split("-", 1)[1]
    full = [json.loads(s) for s in (d / "policies.jsonl").read_text().splitlines()]
    margins = np.load(d / "margins.npy")
    rec = []
    valid = []
    with pack(d, "private") as z:
        for j in range(8):
            t, a = TASKS[j // 2], ARCH[j % 2]
            perm = z[f"perm{j}"]
            toggles = ((MASKS[:, None] >> np.arange(16)) & 1) @ (1 << perm)
            for s in range(16):
                i = 16 * j + s
                u = int(z[f"u{j}"][s - 16])
                x = int(z[f"raw{j}"][s - 16])
                y = int(z[f"y{j}"][s - 16])
                start = time.process_time_ns()
                decoded = semantic(x ^ toggles, t)
                v = (decoded == u) & (truth(decoded, t) == y)
                elapsed = time.process_time_ns() - start
                assert v[0]
                valid.append(v)
                clean = bool((margins[i, 0] > 0) == y)
                g = [[set(pool) for pool in group] for group in full[i][1]]
                r = score(g, set(MASKS[v]), clean, 16)
                if t != "T3":
                    assert not r["lost"]
                r.update(
                    task=t,
                    arch=a,
                    u=u,
                    x=x,
                    i=i,
                    semantic_ns=elapsed,
                    err1=float(z[f"errors{j}"][:-16, 0].mean()),
                    err2=float(z[f"errors{j}"][:-16, 1].mean()),
                    corr=float(np.corrcoef(z[f"errors{j}"][:-16].T)[0, 1]),
                )
                for arm, col in [("min", 1), ("U", 0), ("stable", 2)]:
                    draw = np.random.default_rng(seed(d, "realization", t, a, s, arm))
                    choices = sorted(g[int(draw.integers(3))][col])
                    m = int(draw.choice(choices)) if choices and clean else 0
                    r["mask" + arm] = int(toggles[INDEX[m]]) if m and v[INDEX[m]] else 0
                rec.append(r)
    np.save(out / "valid.npy", valid)
    with (out / "snapshot.jsonl").open("x") as log:
        for p, name in enumerate(POL):
            for rep in range(2):
                with pack(d, f"live{p}{rep}") as z:
                    events = z["events"].reshape(128, 2, 696, 6)
                    counts = z["counts"].reshape(128, 2)
                for i, r in enumerate(rec):
                    v = valid[i]
                    clean = r["clean"]
                    for mode in range(2):
                        ev = events[i, mode]
                        used = int(counts[i, mode])
                        for k in [16, 64, 128, 256, 696] if not mode else [0]:
                            n = k or (used - int(ev[used - 1, 4:].max() > 50000000))
                            cost = ev[(k or used) - 1]
                            pool = candidates(ev, n, p)
                            value = (
                                float(v[pool].mean()) if clean and len(pool) else 0.0
                            )
                            key = f"{name}{k}"
                            r[key] = r.get(key, 0) + value / 2
                            skip = int(not clean or not len(pool))
                            print(
                                json.dumps(
                                    [
                                        i,
                                        p,
                                        rep,
                                        k,
                                        n,
                                        k or used,
                                        int(cost[4]),
                                        int(cost[5]),
                                        int(cost[2]),
                                        len(pool),
                                        value,
                                        skip,
                                    ]
                                ),
                                file=log,
                            )
                            if k == 696:
                                order = np.random.default_rng(
                                    seed(
                                        d,
                                        "reuse",
                                        r["task"],
                                        r["arch"],
                                        i % 16,
                                        name,
                                        rep,
                                    )
                                )
                                st = time.perf_counter_ns()
                                ranking = (
                                    order.permutation(pool).tolist() if clean else []
                                )
                                if clean and p == 3:
                                    groups = full[i][1]
                                    f = set().union(*(set(g[0]) for g in groups))
                                    other = sorted(f - set(MASKS[pool]))
                                    tier: dict = {}
                                    for m in other:
                                        b = m.bit_count()
                                        tier.setdefault(
                                            sum(
                                                (m ^ z).bit_count() == 2
                                                and z.bit_count() == b
                                                for z in f
                                            )
                                            / (b * (16 - b)),
                                            [],
                                        ).append(int(INDEX[m]))
                                    for val in sorted(tier, reverse=True):
                                        ranking.extend(
                                            order.permutation(tier[val]).tolist()
                                        )
                                chosen = ranking[:8]
                                overhead = time.perf_counter_ns() - st
                                r[f"order{p}{rep}"] = [
                                    chosen,
                                    [int(v[m]) for m in chosen],
                                    overhead,
                                ]
    for r in rec:
        for h, k in [("H3", 128), ("H4", 0)]:
            r[h] = r[f"exact{k}"] - r[f"adaptive{k}"]
    (out / "scores.json").write_text(json.dumps(rec))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
