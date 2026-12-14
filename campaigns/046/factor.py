import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from core import arms, caps, ids, live, masks, orders, rng, root, size
from policy import checked, choose, domains, lower, pools

out = Path(sys.argv[1])
b = int(out.name[-1])
get = live(root / f"cold-{b}")
z = checked(b)
valid, clean = z["v"], z["ok"]


def digest(a):
    return hashlib.sha256(a[:, :2].tobytes()).hexdigest()


def score(t):
    return float(v[t].mean()) if len(t) and ok else 0.0


def certificate(a, q):
    observations = {int(m): int(l % 2) for m, l in a[:, :2]}
    observations[0] = 0
    start = time.monotonic_ns()
    screened = [int(masks[x]) for x in q if observations[int(masks[x])]]
    off = time.monotonic_ns() - start
    start = time.monotonic_ns()
    payload = json.dumps(
        [
            [m, [[int(t), observations[int(t)]] for t in [0, *masks[lower[ids[m]]]]]]
            for m in screened
        ]
    )
    serial = time.monotonic_ns() - start
    start = time.monotonic_ns()
    result = []
    for m, proof in json.loads(payload):
        u = (m - 1) & m
        req = {0}
        while u:
            req.add(u)
            u = (u - 1) & m
        assert (
            set(dict(proof)) == req
            and all(observations[t] == val == 0 for t, val in proof)
            and observations[m] == 1
        )
        result.append(m)
    assert result == screened and len(q) == len(result)
    return off, serial, time.monotonic_ns() - start, payload


def factor(i, r):
    gate = {}
    for o in range(3):
        full = get(i, r, o)
        for radius in (3, 2, 1):
            a = (
                full
                if radius == 3
                else full[size[ids[full[:, 0]]] <= radius]
                if o < 2
                else get(i, r, 2 + radius)
            )
            assert len(a) == [0, 16, 136, 696][radius]
            prev: dict = {}
            for n in sorted({min(len(a), x) for x in [16, 64, 128, 136, 256, 696]}):
                seq = a[:n]
                h = digest(seq)
                f, m, u, scores = pools(seq)
                for k in range(1, 4) if radius == 3 else [radius]:
                    for mode, eligible in domains(k):
                        base = [
                            i,
                            r,
                            orders[o],
                            radius,
                            n,
                            k,
                            mode,
                            h,
                            int(ok),
                            int((size[ids[seq[:, 0]]] > k).sum()),
                        ]
                        for code, p in [("A", f), ("M", m)]:
                            use = p & eligible
                            ties = choose(use, scores)
                            key = k, mode, code
                            old, g = prev.get(key, (0, 0))
                            count = int(use.sum())
                            good = int(v[use].sum())
                            assert (
                                count >= old and good >= g and count - good >= old - g
                            )
                            prev[key] = (count, good)
                            values = [score(t) for t in ties]
                            if code == "A":
                                allties = ties
                            row = [
                                *base,
                                int((eligible & f).sum()),
                                int((eligible & u).sum()),
                                int((eligible & f & ~m & ~u).sum()),
                                code,
                                count,
                                good,
                                count - old,
                                good - g,
                                int(old > 0 and good * old < g * count),
                            ]
                            for t, y, other in zip(ties, values, allties, strict=True):
                                row.extend(
                                    [
                                        len(t),
                                        y,
                                        len(
                                            np.intersect1d(t, other, assume_unique=True)
                                        ),
                                    ]
                                )
                            writer.writerow(row)
                            if (radius, n, k, mode) == (3, 128, 2, "le"):
                                for rank, t, y in zip(
                                    "USDL", ties, values, strict=True
                                ):
                                    gate[orders[o] + code + "-" + rank] = (h, t, y)
    return gate


def private(i, r, gate):
    for j, cap in enumerate(caps):
        for l, arm in enumerate(arms):
            raw = get(i, r, 5 + j * 5 + l)
            cpu, wall = map(int, raw[-1, 4:6])
            late = int(cap > 0 and max(cpu, wall) > cap)
            a = raw[: len(raw) - late]
            f, m, u, scores = pools(a)
            filtered = l in (0, 2)
            use = (m if filtered else f) & (size <= 2)
            t = choose(use, scores)[[1, 1, 0, 1, 2][l]]
            y = score(t)
            if len(a):
                assert (len(t), int(masks[t].sum())) == tuple(a[-1, [3, 6]]), (
                    i,
                    r,
                    arm,
                    len(a),
                    t,
                    a[-1],
                )
                assert np.array_equal(a[:, 7], use[ids[a[:, 0]]])
            if not cap:
                h, t0, y0 = gate["ADA-S" if l == 3 else arm]
                assert h == digest(a) and np.array_equal(t, t0) and abs(y - y0) <= 1e-12
            draw = (
                int(rng(b, i, r, "AD" if l == 3 else "C", "draw").choice(t))
                if len(t)
                else 0
            )
            if filtered and draw:
                off, serial, replay, payload = certificate(a, [draw])
            else:
                off, serial, replay, payload = 0, 0, 0, "[]"
            reason = (
                "clean_error"
                if not ok
                else (
                    "late"
                    if late and not len(a)
                    else "UNKNOWN"
                    if filtered and (u & (size <= 2)).any()
                    else "no_eligible"
                )
                if not draw
                else "valid"
                if v[draw]
                else "invalid"
            )
            private_writer.writerow(
                [
                    i,
                    r,
                    arm,
                    cap,
                    len(raw) + 1,
                    len(a),
                    late,
                    max(0, max(cpu, wall) - cap) if cap else 0,
                    cpu,
                    wall,
                    raw[-1, 2],
                    len(t),
                    y,
                    draw,
                    reason,
                    off,
                    serial,
                    replay,
                    payload,
                    digest(a),
                ]
            )


with (
    gzip.open(out / "panels.csv.gz", "wt") as stream,
    (out / "private.csv").open("x") as log,
):
    writer = csv.writer(stream)
    writer.writerow(
        [
            "i",
            "r",
            "order",
            "radius",
            "n",
            "k",
            "mode",
            "sha",
            "ok",
            "outside",
            "flips",
            "unknown",
            "refuted",
            "support",
            "N",
            "G",
            "newN",
            "newG",
            "diluted",
            "U",
            "yU",
            "overlapU",
            "S",
            "yS",
            "overlapS",
            "D",
            "yD",
            "overlapD",
            "L",
            "yL",
            "overlapL",
        ]
    )
    private_writer = csv.writer(log)
    private_writer.writerow(
        [
            "i",
            "r",
            "arm",
            "cap",
            "rows",
            "edits",
            "late",
            "over",
            "cpu",
            "wall",
            "checks",
            "ties",
            "y",
            "draw",
            "status",
            "screen",
            "serialize",
            "replay",
            "proof",
            "sha",
        ]
    )
    for i in range(128):
        ok, v = clean[i], valid[i]
        for r in range(2):
            private(i, r, factor(i, r))
