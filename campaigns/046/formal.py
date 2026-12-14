import csv
import json
import sys
from collections import Counter
from pathlib import Path

out = Path(sys.argv[1])
D = set(range(1, 8))
families = [{x for x in D if i >> (x - 1) & 1} for i in range(128)]


def lower(x):
    t = (x - 1) & x
    while t:
        yield t
        t = (t - 1) & x


def minimal(f):
    a = {x for x in f if not f.intersection(lower(x))}
    assert a == {x for x in f if all(x == y or x | y != x for y in f)}
    return a


stats: Counter[str] = Counter()
examples: dict = {}
for v in families:
    closed = all(set(lower(x)) <= v for x in v)
    agree = True
    for f in families:
        a = minimal(f) & v
        b = minimal(f & v)
        assert a <= b and bool(b) == bool(f & v)
        assert bool(a) == any(not any(y != x and y & x == y for y in f) for x in f & v)
        assert (a == b) == all(
            not f.intersection(lower(x)) or bool((f & v).intersection(lower(x)))
            for x in f & v
        )
        agree &= a == b
        case = "equal" if a == b else "partial" if a else "loss"
        for key in [case] + [
            k
            for k, u in [
                ("emptyV", not v),
                ("noFlip", not f),
                ("fixed", not closed and a == b and b),
                ("invalid", f and v and not f & v),
            ]
            if u
        ]:
            stats[key] += 1
            examples.setdefault(key, list(map(sorted, (f, v, a, b))))
        for k in range(1, 4):
            e = {x for x in D if x.bit_count() == k}
            l = {x for x in D if x.bit_count() <= k}
            for g in (f, f & v):
                assert minimal(g & e) == g & e and minimal(g & l) == minimal(g) & l
                stats["exact_diff"] += int(minimal(g) & e != g & e)
    assert agree == closed
    stats["closed"] += int(closed)
with Path("paper/review045/witness.csv").open() as stream:
    r = list(csv.DictReader(stream))
F = {int(x["raw_mask"]) for x in r if float(x["margin"]) > 0}
V = set()
for row in r:
    m = int(row["raw_mask"])
    z = 27761 ^ m
    u = (
        (z % 1024)
        ^ (256 if z & 3072 == 3072 else 0)
        ^ (512 if z & 12288 == 12288 else 0)
    )
    assert (u == 369) == bool(int(row["valid"]))
    if u == 369:
        V.add(m)
assert len(r) == 697 and 0 not in F and not minimal(F) & V and len(minimal(F)) == 7
proof = {x: {y: [y in F, y in V] for y in [0, *lower(x), x]} for x in minimal(F & V)}
assert len(proof) == 2
result = {
    "stats": stats,
    "examples": examples,
    "proof": proof,
    "minima": sorted(minimal(F)),
}
(out / "formal.json").write_text(json.dumps(result))
print(stats, proof)
