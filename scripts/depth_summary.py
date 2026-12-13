import csv
from itertools import product

import iteration_audit
import numpy as np
from depth_checks import OUT


def main():
    index = np.array(list(product(range(5), repeat=5)))
    comparisons = []

    def read(name):
        with (OUT / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    def compare(task, method, metric, base, a, b):
        delta = a - b
        lo, hi = np.quantile(delta[index].mean(1), [0.025, 0.975])
        comparisons.append(
            {
                "task": task,
                "method": method,
                "metric": metric,
                "reference": base,
                "mean": a.mean(),
                "sd": a.std(ddof=1),
                "difference": delta.mean(),
                "lo": lo,
                "hi": hi,
            }
        )

    for name in (
        "vision",
        "repairs",
        "fibers",
        "discoveries",
        "criteria",
        "adaptation",
    ):
        data = read(name)
        for r in data:
            if name == "repairs":
                r["method"] += "_" + r["objective"]
            if name == "fibers":
                r["method"] = r["arm"]
            if name == "criteria":
                r["method"] = r["criterion"]
            if name == "adaptation":
                r["method"] = r["arm"]
                r["task"] = r["cell"]
        for task in sorted({r.get("task", r.get("arch")) for r in data}):
            rows = [r for r in data if r.get("task", r.get("arch")) == task]
            keys, refs = {
                "vision": ("accuracy worst lost", ["parent", "balanced"]),
                "repairs": (
                    "shift iid lost retained fixed",
                    ["continued_mean", "minimal_mean", "alternatives_mean"],
                ),
                "fibers": ("worst lost aligned", ["uniform"]),
                "discoveries": ("hit truth valid size", ["matched", "minimal"]),
                "criteria": ("size worst_decision worst_truth", ["bayes"]),
                "adaptation": ("hits change accepted diagnostic", ["heuristic"]),
            }[name]
            for metric in keys.split():
                methods = {}
                for m in {r["method"] for r in rows}:
                    a = []
                    for seed in ("11", "23", "37", "53", "71"):
                        vals = [
                            float({"True": 1, "False": 0}.get(r[metric], r[metric]))
                            for r in rows
                            if r["method"] == m and r["seed"] == seed
                        ]
                        assert vals
                        a.append(
                            sum(vals)
                            if name == "discoveries" and metric != "size"
                            else np.mean(vals)
                        )
                    methods[m] = np.array(a)
                for m in sorted(methods):
                    for ref in refs:
                        compare(
                            name + "_" + task, m, metric, ref, methods[m], methods[ref]
                        )
    for k, label in enumerate(("tool_order", "intervention_order", "description")):
        for metric in ("hits", "change", "accepted", "diagnostic"):
            pair = np.array(
                [
                    [
                        np.mean(
                            [
                                float(r[metric])
                                for r in data
                                if r["seed"] == seed
                                and r["arm"] == "single"
                                and r["cell"][k] == v
                            ]
                        )
                        for seed in ("11", "23", "37", "53", "71")
                    ]
                    for v in ("0", "1")
                ]
            )
            compare("factor", label, metric, "off", pair[1], pair[0])
    iteration_audit.OUT = OUT
    iteration_audit.save("summary", comparisons)


if __name__ == "__main__":
    main()
