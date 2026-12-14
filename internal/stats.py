import csv

import numpy as np

from internal.domain import OUT, write


def read(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def summarize():
    data = read("cells")
    paired = []
    summary = []
    screens = []
    draws = np.random.default_rng(10500).integers(8, size=(20000, 8))
    for task in ["switch", "andor"]:
        d = [r for r in data if (int(r["seed"]) < 10109) == (task == "switch")]
        arms = {}
        for name in dict.fromkeys(v["arm"] for v in d):
            cells = [r for r in d if r["arm"] == name]
            assert len(cells) == 8
            values = {
                k: np.array([float(r[k]) for r in cells]) for k in list(cells[0])[2:]
            }
            arms[name] = values
            summary.append(
                {"task": task, "arm": name, **{k: w.mean() for k, w in values.items()}}
            )

        def pair(a, b, k, task=task, arms=arms):
            delta = arms[a][k] - arms[b][k]
            lo, hi = np.percentile(delta[draws].mean(1), [2.5, 97.5])
            paired.append(
                {
                    "task": task,
                    "arm": a,
                    "ref": b,
                    "metric": k,
                    "mean": delta.mean(),
                    "low": lo,
                    "high": hi,
                    "positive": (delta > 0).sum(),
                }
            )
            return delta.mean(), lo

        general = []
        for name in [
            "uniform",
            "matched",
            "diverse",
            "near",
            "smallest",
            "gradient",
            "joint",
        ]:
            gain, lo = pair("minimal", name, "shift")
            if name in ["uniform", "matched", "diverse"]:
                general.append(gain >= 2 and lo > 0)
        pair("allMinimal", "allRandom", "shift")
        for name in [
            "target",
            "layer",
            "head",
            "expand",
            "project",
            "rank",
            "randomMask",
            "scratch",
        ]:
            for ref in ["full", "randomMask", "ordinaryMask"]:
                if name != ref:
                    for k in [
                        "shift",
                        "correction",
                        "damage",
                        "relapse",
                        "correctRegions",
                    ]:
                        pair(name, ref, k)
        t, r, f = [
            {k: v.mean() for k, v in arms[a].items()}
            for a in ["target", "randomMask", "full"]
        ]
        screens.append(
            {
                "task": task,
                "generalization": all(general),
                "parameter": t["changed"] <= 0.25 * t["total"]
                and t["shift"] >= f["shift"] - 1
                and t["shift"] >= r["shift"] + 2,
                "precision": t["damage"] <= r["damage"] - 2
                and t["correction"] >= r["correction"],
                "stability": t["relapse"] < r["relapse"]
                and t["correction"] >= r["correction"],
                "coverage": t["correctRegions"] > f["correctRegions"]
                and t["damage"] <= f["damage"],
                "compute": np.mean(
                    [
                        float(v["relative"])
                        for v in read("diagnostics")
                        if (int(v["seed"]) < 10109) == (task == "switch")
                    ]
                )
                <= 0.8,
                "labels": "untested",
            }
        )
    write("means", summary)
    write("paired", paired)
    write("screens", screens)


if __name__ == "__main__":
    summarize()
