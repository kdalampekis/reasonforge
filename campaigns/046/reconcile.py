import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from core import arms, caps, ids, live, masks, root, size
from gate import folder
from history import read
from policy import checked

out = Path(sys.argv[1])
subset = ((masks[:, None] & masks) == masks) & (size[:, None] > size) & (size > 0)
ix, jx = np.nonzero(subset)


def count(bits):
    return np.bincount(ix, weights=bits[jx], minlength=697)


required = subset.sum(1)
tot = 0
proofs = 0
fixed = 0
for b in range(1, 5):
    z = checked(b)
    ok = z["ok"]
    F, V = z["f"], z["v"]
    get = live(root / f"cold-{b}")
    with np.load(root / f"cold-{b}/events.npz") as raw:
        tot += int(raw["length"].sum() + raw["length"].size)
        if b == 1:
            event = raw["data"]
            for k in range(5, 8):
                assert np.array_equal(
                    event[0, 0, k, :128, :2], event[0, 0, 0, :128, :2]
                )
            assert not np.array_equal(
                event[0, 0, 8, :128, :2], event[0, 0, 2, :128, :2]
            )
    with np.load(root / f"fixed-{b}/events.npz") as fixedz:
        fixed += int(fixedz["length"].sum() + 1280)
    for i in range(128):
        f, v = F[i], V[i]
        p = f & (count(f) == 0)
        q = f & v & (count(f & v) == 0)
        assert not np.any(p & v & ~q)
        for r in range(2):
            for o in range(5):
                a = get(i, r, o)
                for n in sorted({min(len(a), k) for k in [16, 64, 128, 136, 256, 696]}):
                    seen = np.zeros(697, bool)
                    seen[ids[a[:n, 0]]] = 1
                    eligible = (
                        seen & f & (count(seen) == required) & (count(seen & f) == 0)
                    )
                    assert np.array_equal(
                        eligible, p & seen & (count(seen) == required)
                    )
                    proofs += int(eligible.sum())
    with gzip.open(root / f"semantic-{b}/meter.csv.gz", "rt") as h:
        for row in csv.DictReader(h):
            i = int(row["i"])
            x = int(row["pick"])
            calls = list(map(int, row["trace"].split()))
            assert len(set(calls)) == len(calls) == int(row["calls"]) <= int(row["cap"])
            if x:
                assert x in calls and F[i, x] and V[i, x]
                if row["policy"] != "A":
                    for t in np.flatnonzero(subset[x] & F[i]):
                        assert row["policy"] == "B" and t in calls and not V[i, t]
    print("checked", b, ok.sum())
print(
    "proof instances",
    proofs,
    "classifier",
    tot,
    fixed,
    513 * 697,
    2 * 5 * 129 + 697 + 129,
    tot + fixed + 513 * 697 + 2 * 5 * 129 + 697 + 129,
)
panel = read(root / "audit-1/panel.csv")
values: dict = {}
for row in panel:
    key = tuple(row[k] for k in ("cell", "radius", "n", "k", "mode"))
    for rank in "USDL":
        label = row["order"] + row["support"] + "-" + rank
        values.setdefault(key, {})[label] = float(row["y" + rank])
with (out / "contrasts.csv").open("x") as h:
    w = csv.writer(h)
    names = sorted(next(iter(values.values())))
    w.writerow(
        [
            "cell",
            "radius",
            "n",
            "k",
            "mode",
            "filter_rank",
            "AD_filter_minus_C",
            "R_filter_minus_C",
            "strictly_better_than_CM-S",
            *names,
        ]
    )
    for key, d in values.items():

        def gain(o, r, d=d):
            return d[o + "M-" + r] - d[o + "A-" + r]

        w.writerow(
            [
                *key,
                gain("C", "S") - gain("C", "U"),
                gain("AD", "S") - gain("C", "S"),
                gain("R", "S") - gain("C", "S"),
                " ".join(a for a in names if d[a] > d["CM-S"] + 1e-12),
                *[d[a] for a in names],
            ]
        )
private = [(b, x) for b in range(1, 5) for x in read(folder(b) / "private.csv")]
with (out / "pareto.csv").open("x") as h:
    w = csv.writer(h)
    w.writerow(
        [
            "cap",
            "block",
            "cell",
            "arm",
            "n",
            "hits16",
            "rows",
            "wall",
            "reserved",
            "weakly_dominates_CM-S",
        ]
    )
    for cap in caps:
        for block in range(5):
            for cell in range(-1, 8):
                group = [
                    x
                    for b, x in private
                    if (not block or b == block)
                    and (cell < 0 or int(x["i"]) // 16 == cell)
                    and int(x["cap"]) == cap
                ]
                for arm in arms:
                    a = [
                        [-16 * float(x["y"]), int(x["rows"]), int(x["wall"])]
                        for x in group
                        if x["arm"] == arm
                    ]
                    avg = np.mean(a, 0)
                    if arm == "CM-S":
                        base = avg
                    w.writerow(
                        [
                            cap,
                            block,
                            cell,
                            arm,
                            len(a),
                            -avg[0],
                            *avg[1:],
                            1,
                            int((avg <= base).all() and (avg < base).any()),
                        ]
                    )
ledger = [json.loads(x) for x in (root / "ledger.jsonl").read_text().splitlines()]
assert sum(t.get("fits", 0) for t in ledger) == 0
