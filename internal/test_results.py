import numpy as np

from internal.stats import read


def test_limits():
    cells = read("cells")
    assert len(cells) == 16 * 27
    for row in cells:
        if row["arm"].startswith("cap"):
            assert float(row["damage"]) <= float(row["arm"][3:]) * 100 + 1e-12
        if row["arm"] == "cap0":
            assert int(row["C"]) > 0
        if row["arm"] == "target":
            assert int(row["changed"]) <= 132
    for seed in range(10101, 10117):
        front = [
            r
            for r in read("frontiers")
            if r["family"] == "ablation" and int(r["seed"]) == seed
        ]
        for k in ["C", "D"]:
            assert (np.diff([int(r[k]) for r in front]) > 0).all()


def test_design():
    assert len(read("images")) == 45
    assert len(read("compressed")) == 16
    for seed in range(10101, 10117):
        d = {r["arm"]: r for r in read("design") if int(r["seed"]) == seed}
        assert len(d) == 10 and d["allMinimal"]["n"] == d["allRandom"]["n"]
        for k in ["n", "positive", "edits"]:
            assert d["minimal"][k] == d["matched"][k]
        assert float(d["minimal"]["minimal"]) == float(d["smallest"]["smallest"]) == 1


def test_compressed():
    for row in read("compressed"):
        assert float(row["different"]) == 0 and float(row["maximumWeight"]) < 1e-10
        assert float(row["cached"]) < float(row["explicit"])
