import csv

import numpy as np

from regional.audit import LOOP, OUT, SEEDS, write

LIMITED = ["uniform", "margin", "diverse", "contrast", "complete", "sufficient"]


def read(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def summarize():
    rows = read("cells")
    means = []
    pairs = []
    gates = []
    draws = np.random.default_rng(9450).integers(5, size=(20000, 5))
    for task, ss in [("switch", list(SEEDS)[:5]), ("andor", list(SEEDS)[5:])]:
        data = [r for r in rows if int(r["seed"]) in ss]
        tables = {}
        for a in dict.fromkeys(r["arm"] for r in data):
            selected = [r for r in data if r["arm"] == a]
            assert len(selected) % 5 == 0
            cols = {
                k: np.array([float(r[k]) for r in selected]).reshape(5, -1)
                for k in list(selected[0])[2:]
            }
            tables[a] = cols
            for j in range(cols["r"].shape[1]):
                means.append(
                    {
                        "task": task,
                        "arm": a,
                        **{k: w[:, j].mean() for k, w in cols.items()},
                    }
                )

        def contrast(a, b, k, tables=tables, task=task):
            def val(table):
                if k == "path":
                    return table["shift"].mean(1)
                if k in ("again", "corrected", "returnedEdges"):
                    return table[k].sum(1)
                return table[k][:, -1]

            v = val(tables[a]) - val(tables[b])
            lo, hi = np.percentile(v[draws].mean(1), [2.5, 97.5])
            pairs.append(
                {
                    "task": task,
                    "arm": a,
                    "ref": b,
                    "metric": k,
                    "mean": v.mean(),
                    "low": lo,
                    "high": hi,
                    "positive": (v > 0).sum(),
                }
            )
            return v.mean()

        def rate(a, tables=tables):
            return tables[a]["again"].sum() / max(1, tables[a]["atRisk"].sum())

        for a in LOOP:
            for b in ["region", "flat", "fresh", "static"]:
                if a != b:
                    for k in ["shift", "clean", "again", "corrected", "returnedEdges"]:
                        contrast(a, b, k)
        for a in LIMITED:
            criteria = [contrast(a, b, "path") for b in LIMITED[:3] if a != b]
            if a in LIMITED[3:]:
                gates.append({"task": task, "arm": a, "passed": min(criteria) >= 2})
        for a in tables:
            if a not in [*LOOP, *LIMITED, "parent", "points"]:
                contrast(a, "points", "shift")
        t = tables["region"]
        passes = all(
            t["shift"][:, -1].mean() >= tables[b]["shift"][:, -1].mean() + 2
            and t["again"].sum() < tables[b]["again"].sum()
            and rate("region") <= rate(b)
            for b in ["fresh", "flat"]
        )
        gates.append(
            {
                "task": task,
                "arm": "region",
                "passed": passes
                and t["clean"][:, -1].mean() >= tables["parent"]["clean"].mean() - 2,
            }
        )
    write("means", means)
    write("paired", pairs)
    write("gates", gates)


if __name__ == "__main__":
    summarize()
