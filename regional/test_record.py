from regional.summarize import LOOP, read


def test_transitions():
    for s in range(9101, 9111):
        data = [r for r in read("cells") if int(r["seed"]) == s]
        for a in LOOP:
            prior = float(data[0]["shift"])
            for r in (v for v in data if v["arm"] == a):
                assert (float(r["shift"]) - prior) * 512 / 100 == int(
                    r["corrected"]
                ) - int(r["again"]) - int(r["first"])
                assert int(r["again"]) <= int(r["atRisk"])
                if a == "hard":
                    assert int(r["lost"]) == 0
                if a in ("budget", "combined"):
                    assert int(r["lost"]) <= int(r["protected"]) * 0.02
                prior = float(r["shift"])


def test_census():
    counts: dict = {}
    for r in read("census"):
        key = r["seed"], r["kind"], r["index"]
        n = sum(int(r[k]) for k in ["good", "bad", "unknown"])
        assert counts.setdefault(key, n) == n
        if r["plan"] == "full":
            assert int(r["unknown"]) == 0
    assert len(counts) * 32 == 56224


def test_history():
    data = read("history")
    assert len(data) == 448
    assert all(int(r["unique"]) <= int(r["events"]) <= int(r["atRisk"]) for r in data)
