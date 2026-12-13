"""Portable table-only integrity checks, with no training inputs or predictions."""

import csv
import json
from pathlib import Path

import numpy as np

T = Path(__file__).parent / "tables"


def read(name):
    with (T / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    slots = read("slots")
    assert len(slots) == 2560 and len({r["u"] for r in slots}) == 320
    assert len({(r["block"], r["u"]) for r in slots}) == 320
    assert all(
        sum(int(r["lost"]) for r in slots if r["task"] == t) == n
        for t, n in [("T0", 0), ("T1", 0), ("T2", 0), ("T3", 147)]
    )
    tests = read("primary")
    assert len(tests) == 4
    blocks = read("blocks")
    for i, (left, right) in enumerate(
        [
            ("Kmin", "KU"),
            ("Kmin", "Kstable"),
            ("exact128", "adaptive128"),
            ("exact0", "adaptive0"),
        ]
    ):
        x = np.array(
            [
                sum(
                    float(s[left]) - float(s[right])
                    for s in slots
                    if int(s["block"]) == j
                )
                / 8
                for j in range(1, 21)
            ]
        )
        assert max(abs(x - np.array([float(r[f"H{i + 1}"]) for r in blocks]))) < 1e-12
        assert np.all(x < 0) if i < 2 else np.all(x > 0)
        mean = float(tests[i]["effect"])
        lo, hi = np.quantile(
            np.random.default_rng(45019).choice(x, (50000, 20)).mean(1), [0.025, 0.975]
        )
        assert (
            max(
                abs(x.mean() - mean),
                abs(lo - float(tests[i]["lo"])),
                abs(hi - float(tests[i]["hi"])),
            )
            < 1e-12
        )
        assert (
            float(tests[i]["p"]) == 2 / 2**20 and float(tests[i]["holm"]) == 8 / 2**20
        )
    assert (T / "decision").read_text() == "C"
    assert all(
        float(r["executed"]) == 697 and int(r["late"]) == 0
        for r in read("cost")
        if r["k"] == "0"
    )
    a = json.loads((T / "resources.json").read_text())
    assert a["fits"] == 192 and a["actual_rows"] <= a["q"] <= 60000000
    assert a["cpu"] + 300 < 43200 and a["mb"] + 512 < 8192
    print("PASS: 2560 slots, 20 blocks, 4 contrasts, Holm, decision, timing and limits")


if __name__ == "__main__":
    main()
