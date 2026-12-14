import csv
import gzip
import hashlib
import sys
from pathlib import Path

import numpy as np
from core import masks, rng, size
from policy import checked, choose, domains, lower, pools

out = Path(sys.argv[1])
b = int(out.name[-1])
z = checked(b)


def search(order, policy, cap, access):
    cache: dict = {}
    proof = []

    def ask(x, sub):
        if x not in cache:
            if len(cache) >= cap:
                return None
            if x not in access:
                access[x] = bool(v[x])
            cache[x] = access[x]
            if sub:
                proof.append(x)
        return cache[x]

    for x in order:
        if policy == "P" and not minimum[x]:
            continue
        if len(cache) >= cap and x not in cache:
            continue
        if not ask(x, False):
            continue
        if policy == "B" and any(ask(t, True) is not False for t in lower[x] if f[t]):
            continue
        return x, cache, proof
    return 0, cache, proof


with (out / "known.csv").open("x") as fp, gzip.open(out / "meter.csv.gz", "wt") as mp:
    known = csv.writer(fp)
    meter = csv.writer(mp)
    known.writerow(
        [
            "i",
            "ok",
            "k",
            "mode",
            "validMask",
            "all",
            "P",
            "B",
            "eqInside",
            "strict",
            "loss",
            "rank",
            "allT",
            "P_T",
            "B_T",
            "allSizes",
            "P_sizes",
            "B_sizes",
        ]
    )
    meter.writerow(
        [
            "i",
            "ok",
            "r",
            "k",
            "mode",
            "rank",
            "sha",
            "policy",
            "cap",
            "pick",
            "hit",
            "calls",
            "invalid",
            "proof",
            "trace",
            "subcalls",
        ]
    )
    for i, (f, v, ok) in enumerate(zip(z["f"], z["v"], z["ok"], strict=True)):
        seq = np.column_stack((masks[1:], f[1:]))
        _, minimum, _, scores = pools(seq)
        valid = f & v
        constrained = pools(np.column_stack((masks[1:], valid[1:])))[1]
        # Independent definition via all known strict submasks.
        for x in np.flatnonzero(f):
            sub = []
            t = (int(masks[x]) - 1) & int(masks[x])
            while t:
                sub.append(t)
                t = (t - 1) & int(masks[x])
            assert sorted(sub) == sorted(masks[lower[x]])
            assert minimum[x] == (not f[lower[x]].any())
            assert constrained[x] == (v[x] and not valid[lower[x]].any())
        assert not (minimum & v & ~constrained).any()
        for k in range(1, 4):
            for mode, domain in domains(k):
                sets = [p & domain for p in [valid, minimum & v, constrained]]
                counts = [int(t.sum()) for t in sets]
                if mode == "le":
                    assert bool(counts[0]) == bool(counts[2])
                winners = [choose(t, scores) for t in sets]
                candidates = np.flatnonzero(f & domain)
                for j, rank in enumerate("USD"):
                    groups = [w[j] for w in winners]
                    known.writerow(
                        [
                            i,
                            int(ok),
                            k,
                            mode,
                            int((v & domain & (size > 0)).sum()),
                            *counts,
                            counts[0] if mode == "eq" else counts[2],
                            int(counts[2] > counts[1]),
                            int(counts[2] > 0 == counts[1]),
                            rank,
                            *map(len, groups),
                            *[
                                "/".join(
                                    map(str, np.bincount(size[g], minlength=4)[1:])
                                )
                                for g in groups
                            ],
                        ]
                    )
                    for r in range(2):
                        perm = rng(b, i, r, f"{mode}{k}{rank}", "semantic").permutation(
                            candidates
                        )
                        order = perm[np.argsort(-scores[j][perm], kind="stable")]
                        h = hashlib.sha256(order.tobytes()).hexdigest()
                        for code, pool in zip("APB", sets, strict=True):
                            access: dict = {}
                            for cap in (1, 4, 16):
                                x, cache, proof = search(order, code, cap, access)
                                assert len(access) == len(cache) <= cap and (
                                    not x or pool[x] and cache[x]
                                )
                                if x and code == "B":
                                    assert all(not cache[t] for t in lower[x] if f[t])
                                meter.writerow(
                                    [
                                        i,
                                        int(ok),
                                        r,
                                        k,
                                        mode,
                                        rank,
                                        h,
                                        code,
                                        cap,
                                        x,
                                        int(ok and bool(x)),
                                        len(cache),
                                        len(cache) - sum(cache.values()),
                                        len(proof),
                                        " ".join(map(str, cache)),
                                        " ".join(map(str, proof)),
                                    ]
                                )
