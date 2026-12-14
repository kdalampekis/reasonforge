import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from core import arms, caps, root
from gate import folder
from history import history, read

out = Path(sys.argv[1])


def save(name, cols, rows):
    with (out / (name + ".csv")).open("x") as file:
        writer = csv.writer(file)
        writer.writerow(cols.split())
        writer.writerows(rows)


def group(table, key, values):
    if key not in table:
        table[key] = np.zeros(len(values))
    table[key] += values


def aggregate():
    main: dict = {}
    meter: dict = {}
    known: dict = {}
    private: dict = defaultdict(list)
    for b in range(1, 5):
        path = folder(b)
        for t in read(path / "private.csv"):
            private[t["arm"], int(t["cap"])].append(t)
        with gzip.open(path / "panels.csv.gz", "rt") as stream:
            for t in csv.DictReader(stream):
                cell = int(t["i"]) // 16
                key = tuple(
                    t[k] for k in ("radius", "n", "k", "mode", "order", "support")
                )
                counts = [
                    int(t[k])
                    for k in [
                        "ok",
                        "outside",
                        "flips",
                        "unknown",
                        "refuted",
                        "N",
                        "G",
                        "newN",
                        "newG",
                        "diluted",
                    ]
                ]
                base: list[float] = [
                    1,
                    *counts,
                    int(counts[5] > 0),
                    int(counts[6] > 0),
                    int(counts[7] == 0),
                ]
                for r in "USDL":
                    base += [float(t["y" + r]), int(t[r]), int(t["overlap" + r])]
                for label in [str(cell), "all"]:
                    group(main, (label, *key), base)
        path = root / f"semantic-{b}"
        for t in read(path / "known.csv"):
            key = (int(t["i"]) // 32, t["k"], t["mode"], t["rank"])
            values = [
                int(t[k])
                for k in [
                    "validMask",
                    "all",
                    "P",
                    "B",
                    "strict",
                    "loss",
                    "allT",
                    "P_T",
                    "B_T",
                ]
            ]
            group(known, key, [1, *values, *[int(x > 0) for x in values[1:4]]])
        with gzip.open(path / "meter.csv.gz", "rt") as stream:
            for t in csv.DictReader(stream):
                key = tuple(t[k] for k in ("k", "mode", "rank", "policy", "cap"))
                values = [1, *[int(t[k]) for k in ["hit", "calls", "invalid", "proof"]]]
                for task in [str(int(t["i"]) // 32), "all"]:
                    group(meter, (task, *key), values)
    for v in main.values():
        for idx in (14, 17, 20, 23):
            v[idx] = 16 * v[idx] / v[0]
    save(
        "panel",
        "cell radius n k mode order support slots ok outside flips unknown refuted N G newN newG diluted nominated coverage noNew yU tiesU overlapU yS tiesS overlapS yD tiesD overlapD yL tiesL overlapL",
        [(*k, *v) for k, v in main.items()],
    )
    save(
        "known",
        "task k mode rank slots validMask all P B strict loss tiesA tiesP tiesB existA existP existB",
        [(*k, *v) for k, v in known.items()],
    )
    save(
        "meter",
        "task k mode rank policy cap slots hit calls invalid proof",
        [(*k, *v) for k, v in meter.items()],
    )
    rows = []
    for cap in caps:
        for arm in arms:
            data = private[arm, cap]
            assert len(data) == 1024
            mat = np.array(
                [
                    [
                        float(t[k])
                        for k in [
                            "rows",
                            "edits",
                            "late",
                            "over",
                            "cpu",
                            "wall",
                            "checks",
                            "ties",
                            "y",
                            "screen",
                            "serialize",
                            "replay",
                        ]
                    ]
                    for t in data
                ]
            )
            valid = sum(t["status"] == "valid" for t in data)
            offered = sum(int(t["draw"]) > 0 for t in data)
            rows.append(
                [
                    arm,
                    cap,
                    *mat.mean(0),
                    valid,
                    offered,
                    np.mean(mat[:, 1] > 0),
                    np.mean((mat[:, 1] < 696) & (mat[:, 2] > 0)),
                    *np.quantile(mat[:, 3], [0.5, 0.95, 1]),
                    *np.quantile(mat[:, 5], [0.5, 0.95, 1]),
                ]
            )
    save(
        "private",
        "arm cap rows edits late over cpu wall checks ties y screen serialize replay valid offered nonempty bound p50over p95over maxover p50wall p95wall maxwall",
        rows,
    )
    print("all private calls", sum(int(t["rows"]) for a in private.values() for t in a))
    print(
        "meter", sum(v[2] for k, v in meter.items() if k[0] == "all" and k[-1] == "16")
    )
    return main


history()
results = aggregate()
g = json.loads((root / "gate-1/gate.json").read_text())
assert not g["eligible"]
for j, a in enumerate(arms):
    y = results[
        "all", "3", "128", "2", "le", "AD" if j == 3 else "C", "A" if j == 3 else a[1]
    ][{"U": 14, "S": 17, "D": 20}[a[-1]]]
    assert abs(y - np.mean(g["hits"], axis=0)[j]) < 1e-12
print("gate reproduced", g["pass"], g["dominates"])
