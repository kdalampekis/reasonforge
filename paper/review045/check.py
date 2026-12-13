"""Standard-library review checks. No model weights or repository needed."""

import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def decode(x):
    return (
        (x & 1023)
        ^ (256 if x & 3072 == 3072 else 0)
        ^ (512 if x & 12288 == 12288 else 0)
    )


def minimal(f):
    return {m for m in f if not any(m != n and m & n == n for n in f)}


def main():
    if not __debug__:
        raise RuntimeError("Leave assertions enabled")
    records = read("witness.csv")
    a = {int(r["raw_mask"]): float(r["margin"]) for r in records}
    assert len(a) == len(records) == 697
    assert set(a) == {
        sum(1 << b for b in c) for k in range(4) for c in combinations(range(16), k)
    }
    f = {m for m, z in a.items() if (z > 0) != (a[0] > 0)}
    v = {m for m in a if decode(27761 ^ m) == 369}
    assert v == {int(r["raw_mask"]) for r in records if int(r["valid"])}
    assert not (minimal(f) & v) and len(minimal(f)) == 7
    assert minimal(f & v) == {
        (1 << 12) | (1 << 13) | (1 << 15),
        (1 << 9) | (1 << 12) | (1 << 15),
    }
    for m in sorted(a):
        if m & ~45056 == 0:
            print(
                [i for i in range(16) if m >> i & 1],
                decode(27761 ^ m),
                round(a[m], 3),
                m in v,
            )
    slots = read("slots.csv")
    lost: dict = defaultdict(int)
    for row in slots:
        exist = bool(int(row["clean"]) and sum(int(row["V" + k]) for k in "123"))
        gap = exist and sum(int(row["T" + k]) for k in "123") == 0
        assert int(row["lost"]) == gap
        lost[row["task"]] += gap
    assert dict(lost) == {"T0": 0, "T1": 0, "T2": 0, "T3": 147}
    assert sum(r["task"] == "T3" for r in slots) == 640
    data: dict = defaultdict(dict)
    for row in read("prefixes.csv"):
        block, i, rep, k, n, g = map(int, row.values())
        assert 0 <= g <= n
        data[k][block, i, rep] = (n, g)
    prior: dict = {}
    for k in (16, 64, 128, 256, 696):
        part = data[k]
        assert len(part) == 5120
        for key, (n, g) in part.items():
            n0, g0 = prior.get(key, (0, 0))
            assert n >= n0 and g >= g0 and g - g0 <= n - n0
        for r in slots:
            count = [part[int(r["block"]), int(r["i"]), j] for j in (0, 1)]
            assert (
                abs(mean(g / max(n, 1) for n, g in count) - float(r["exact" + str(k)]))
                < 1e-12
            )
        print(
            k,
            *(
                round(mean(x), 6)
                for x in (
                    [n for n, g in part.values()],
                    [g for n, g in part.values()],
                    [g > 0 for n, g in part.values()],
                    [g / max(n, 1) for n, g in part.values()],
                )
            ),
        )
        prior = part
    print("PASS: complete witness, all loss flags and 5120 prefix sequences")


if __name__ == "__main__":
    main()
