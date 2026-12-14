"""Run on the archived tables, without training."""

import csv
from pathlib import Path

import numpy as np


def rows(name):
    with (Path("transfer") / name).open() as stream:
        return list(csv.DictReader(stream))


def test_failures():
    data = rows("diagnosis/slots.csv")
    assert len(data) == 4096
    failures = [t for t in data if t["cause"] != "available"]
    assert (
        len(failures) == 2515 and sum(int(x["actualMenu"]) > 0 for x in failures) == 867
    )
    assert all(
        int(t["menu"]) <= int(t["fixed"]) <= int(t["semantic"]) <= int(t["free"])
        for t in data
    )


def test_independent():
    effects = rows("independent/effects.csv")
    assert len(effects) == 1408
    for t in rows("independent/tests.csv"):
        v = []
        for seed in range(6101, 6117):
            group = [r for r in effects if r["seed"] == str(seed)]
            diff = sum(
                round(float(r["shift"]) * 1024)
                * ((r["arm"] == t["arm"]) - (r["arm"] == t["control"]))
                for r in group
            )
            v.append(diff)
        assert abs(np.mean(v) * 100 / 8192 - float(t["mean"])) < 1e-12
        signs = 1 - 2 * ((np.arange(65536)[:, None] >> np.arange(16)) & 1)
        assert np.mean(abs(signs @ np.array(v)) >= abs(sum(v))) == float(t["exact"])
    for t in rows("independent/proofs.csv"):
        assert int(t["kept"]) <= int(t["valid"])
        assert (
            int(t["fullRegionFixed"]) <= int(t["oldErrorsFixed"]) <= int(t["invalid"])
        )


def test_exposure():
    for name in ("pilot", "independent"):
        for t in rows(name + "/exposure.csv"):
            if int(t["terms"]) <= 2:
                assert not any(int(t[k]) for k in ["two", "two2", "twoLocal"])
        for t in rows(name + "/effects.csv"):
            if t["arm"] != "parent":
                assert float(t["orbit_bits"]) == 0
            if t["arm"] in ["complete", "interact", "group", "random", "two"]:
                for k in ["sr", "nr", "joint"]:
                    assert (
                        0
                        <= float(t[k])
                        <= float(t[{"sr": "S", "nr": "N", "joint": "J"}[k]])
                    )
