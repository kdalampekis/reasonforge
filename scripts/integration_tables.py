import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from reasonforge.memory import atomic

out = Path("results/integration")


def read(p):
    return json.loads(Path(p).read_text())


def write(name, rows):
    with (out / f"{name}.csv").open("w") as f:
        table = csv.DictWriter(
            f,
            fieldnames=sorted(set().union(*(r.keys() for r in rows))),
            lineterminator="\n",
        )
        table.writeheader()
        table.writerows(rows)


def main() -> None:
    rows = []
    raw: dict = {}
    for exp in ("factor", "env", "classifier", "rgb", "balance"):
        raw[exp] = []
        for path in sorted(Path(f"artifacts/{exp}_v5").glob("*/done.json")):
            d = read(path)
            task = exp + "_" + d["task"] if "task" in d else exp
            for r in d["rows"]:
                r.pop("curve", None)
                if exp == "env":
                    for k, v in zip(
                        (
                            "uniform",
                            "aligned",
                            "reversed",
                            "strict_aligned",
                            "strict_reverse",
                        ),
                        r["accuracy"],
                    ):
                        r[k] = v
                if exp == "classifier":
                    r["missing_accuracy"] = r["missing"]["accuracy"]
                rows.append(
                    dict(
                        task=task,
                        seed=d["seed"],
                        **{
                            k: v
                            for k, v in r.items()
                            if isinstance(v, (int, str, float))
                        },
                    )
                )
            if exp == "env":
                for layer in d["layers"]:
                    for key in ("balanced", "full"):
                        for trial in layer[key]:
                            trial.pop("pred", None)
            raw[exp].append(d)
    for path in sorted(Path("artifacts/local_v5").glob("*/*/record.json")):
        d = read(path)
        usage = [read(f) for f in path.parent.glob("response*.json")]
        d.update(
            prompt=sum(u["prompt_eval_count"] for u in usage),
            completion=sum(u["eval_count"] for u in usage),
        )
        if usage:
            d["reversed_menu"] = read(
                f"artifacts/menu_v5/{d['policy']}/{d['seed']}/done.json"
            )
        raw.setdefault("local", []).append(d)
        rows.append(
            {
                "task": "agent",
                "seed": d["seed"],
                "method": d["policy"],
                "tool": d["tool"],
                "semantic": d["semantic"],
                "hits": d["hits"],
                "diagnostic": sum(d["diagnostic"]) + int(d["collision"] == "no"),
                "accepted": int(d["ranking"]["selected"] is not None),
                "prompt": d["prompt"],
                "completion": d["completion"],
                "seconds": d["elapsed"],
                "new_failures": sum(
                    r["new_failures"] for r in d["ranking"]["evaluated"]
                ),
            }
        )
    write("runs", rows)
    atomic(out / "evidence.json", raw)
    ix = np.array(list(product(range(5), repeat=5)))
    stats = []

    def compare(task, method, key, x, b, ref):
        delta = x - b
        lo, hi = np.quantile(delta[ix].mean(1), [0.025, 0.975])
        stats.append(
            {
                "task": task,
                "method": method,
                "metric": key,
                "mean": x.mean(),
                "sd": x.std(ddof=1),
                "reference": ref,
                "delta": delta.mean(),
                "lo": lo,
                "hi": hi,
            }
        )

    for task in sorted({r["task"] for r in rows}):
        group = [r for r in rows if r["task"] == task]
        methods = {r["method"] for r in group}
        ref = {
            "factor": "000000",
            "env": "uniform",
            "agent": "heuristic",
            "balance": "frequency",
            "classifier": "neural",
            "rgb": "continued",
        }[task.split("_")[0]]
        for method in sorted(methods):
            base = ref
            if task == "factor" and (
                method.endswith("_1") or (len(method) == 6 and method[3] == "1")
            ):
                base = "000100"
            a = sorted(
                [r for r in group if r["method"] == method], key=lambda r: r["seed"]
            )
            b = sorted(
                [r for r in group if r["method"] == base], key=lambda r: r["seed"]
            )
            assert (
                [r["seed"] for r in a] == [r["seed"] for r in b] == [11, 23, 37, 53, 71]
            )
            for key, val in a[0].items():
                if key != "seed" and isinstance(val, (int, float)) and key in b[0]:
                    compare(
                        task,
                        method,
                        key,
                        np.array([r[key] for r in a]),
                        np.array([r[key] for r in b]),
                        base,
                    )
        if task == "factor":
            for semantic in ("0", "1", "all"):
                for j, label in enumerate(
                    ("formal", "approx", "margin", "validity", "probability", "reuse")
                ):
                    if semantic != "all" and j == 3:
                        continue
                    for k in ("hits", "valid", "diversity", "accuracy", "lost"):
                        levels = []
                        for setting in ("0", "1"):
                            levels.append(
                                np.array(
                                    [
                                        np.mean(
                                            [
                                                r[k]
                                                for r in group
                                                if r["seed"] == s
                                                and r["method"].isdigit()
                                                and r["method"][j] == setting
                                                and (
                                                    semantic == "all"
                                                    or r["method"][3] == semantic
                                                )
                                            ]
                                        )
                                        for s in (11, 23, 37, 53, 71)
                                    ]
                                )
                            )
                        compare(
                            "effect_" + semantic, label, k, levels[1], levels[0], "off"
                        )
    write("summary", stats)


if __name__ == "__main__":
    main()
