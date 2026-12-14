import numpy as np

from iterative.diagnosis import gate, read


def test_outcomes():
    assert not gate("dev") and not gate("new")
    for panel in ["dev", "new"]:
        cells = read(panel + "_cells")
        base = {
            (t["seed"], t["arch"]): float(t["shift"])
            for t in cells
            if t["arm"] == "parent"
        }
        assert len(base) == 16
        for t in cells:
            difference = float(t["shift"]) - base[t["seed"], t["arch"]]
            assert (
                abs(difference - 100 * (int(t["fixed"]) - int(t["broken"])) / 1024)
                < 1e-10
            )
            assert int(t["kept"]) <= int(t["valid"])
        for r in read(panel + "_geometry"):
            if r["arm"] == "mean":
                assert float(r["grad"]) < 1e-10 and float(r["disagree"]) == 0
        for r in read(panel + "_student"):
            if r["arm"] == "repeat":
                assert any(
                    t["arm"] == "property"
                    and all(t[k] == r[k] for k in ("seed", "arch", "shift"))
                    for t in cells
                )


def test_trajectory():
    for row in read("cells"):
        assert int(row["devFirst"]) + int(row["devAgain"]) == int(row["devRegressed"])
        assert int(row["trainFirst"]) + int(row["trainAgain"]) == int(
            row["trainRegressed"]
        )
    s = read("blocks")
    for ref in ("fresh", "shuffle"):
        means = [
            np.array([float(v["path"]) for v in s if v["arm"] == a])
            for a in ["reason", ref]
        ]
        assert (means[0] < means[1]).all()


def test_reliability():
    assert len(read("reliability")) == 2048
    for t in read("reliability"):
        assert int(t["nuisance"]) <= int(t["invariant"]) <= int(t["contrasts"])
        assert int(t["correct"]) == 1
    assert all(int(t["wrong"]) == 0 for t in read("support") if t["arm"] == "support")
