import csv
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

from reasonforge.memory import atomic

OUT = Path("results/discovery")


def read(p):
    return json.loads(Path(p).read_text())


def write(name, rows):
    with (OUT / f"{name}.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=sorted(set().union(*(r.keys() for r in rows))),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    rows = []
    raw: dict = {}

    def add(task, seed, method, **metrics):
        rows.append(dict(task=task, seed=seed, method=method, **metrics))

    for name in (
        "acquire_v4",
        "filtered_v4",
        "native_v4",
        "gates_v4",
        "diagnosis_v4",
        "probability_v1",
        "prob_controls_v1",
    ):
        raw[name] = []
        for path in sorted(Path(f"artifacts/{name}").glob("*/done.json")):
            d = read(path)
            seed = d["seed"]
            if name in ("acquire_v4", "filtered_v4"):
                for r in d["rows"]:
                    r.pop("curve")
                    method = r.pop("method")
                    if method == "blind_flip":
                        task = "acquire"
                    else:
                        task = name.split("_")[0]
                    r["any_hit"] = int(r["first"] is not None)
                    r["censored_first"] = r.pop("first") or r["budget"] + 1
                    add(
                        f"{task}_{d['task']}_{r['budget']}",
                        seed,
                        method,
                        base=d["shift"],
                        aligned=d["iid"],
                        **r,
                    )
                continue
            if name == "prob_controls_v1":
                for r in d["rows"]:
                    r.pop("curve")
                    add(
                        "pr5",
                        seed,
                        r["method"],
                        **{
                            k: r[k] for k in ("hits", "accuracy", "mlp", "lost", "kept")
                        },
                    )
            if name == "native_v4":
                info = read(path.parent / "gradient64.json")
                task = d["task"]
                for method, (cos, dist) in info["gradients"].items():
                    add(
                        "gradient_" + task,
                        seed,
                        method,
                        cos=cos,
                        distance=dist,
                        coverage=info["region"] / info["wrong"],
                        within=info["region"] / info["selected_wrong"],
                        singleton=info["singleton"] / info["sources"],
                    )
                for r in d["rows"]:
                    r.pop("curve")
                    add(
                        "native_" + task,
                        seed,
                        r["method"],
                        **{
                            k: r[k]
                            for k in (
                                "accuracy",
                                "vary",
                                "joint",
                                "seconds",
                                "center_wrong",
                                "disagree",
                            )
                        },
                    )
            if name == "diagnosis_v4":
                for r in d["models"]:
                    r.pop("curve")
                    add(
                        "layers",
                        seed,
                        r["method"],
                        **{k: r[k] for k in ("errors", "inconsistent", "dev", "lost")},
                    )
            if name == "gates_v4":
                for r in d["models"]:
                    r.pop("curve")
                    add(
                        "gates",
                        seed,
                        r["method"],
                        **dict(
                            zip(
                                (
                                    "improved",
                                    "corrupted",
                                    "inconsistent",
                                    "removed",
                                    "kept",
                                    "corrected",
                                    "lost",
                                ),
                                r["metrics"],
                            )
                        ),
                    )
                for key in ("pairs", "triples"):
                    diff = np.array([r["interaction"] for r in d[key]])
                    add(
                        "interaction",
                        seed,
                        key,
                        nonzero=int(np.any(diff, 1).sum()),
                        joint=int(((diff[:, 0] > 0) & (diff[:, 1] > 0)).sum()),
                        favorable=int(((diff[:, 0] > 0) & (diff[:, 1] < 0)).sum()),
                    )
            if name == "probability_v1":
                for trial in d["trials"]:
                    task = trial["task"]
                    add(task, seed, "neural", accuracy=trial["neural"])
                    for r in trial["models"]:
                        r.pop("curve")
                        add(
                            task,
                            seed,
                            r["kind"] + "_" + r["method"],
                            accuracy=r["accuracy"],
                            hits=r["hits"],
                        )
                for v in d["priors"]:
                    risks = [float(Fraction(a["risk"])) for a in v["reasons"]]
                    witness = [float(Fraction(w)) for _, w in v["witnesses"]]
                    count, mass = v["repairs"]
                    add(
                        "priors",
                        seed,
                        v["prior"],
                        logical=len(v["reasons"][0]["fixed"]),
                        short=len(v["short"]["fixed"]),
                        gap=float(Fraction(v["reasons"][0]["gap"])),
                        risk=risks[0],
                        maxrisk=max(risks),
                        mpe=witness[0],
                        smt=witness[1],
                        random=witness[2],
                        dependency=float(Fraction(v["dependency"])),
                        drift_count=count["drift"],
                        drift_mass=mass["drift"],
                        error_count=count["error"],
                        error_mass=mass["error"],
                    )
            raw[name].append(d)
    for d in read("results/discovery/scientist.json")["records"]:
        add(
            "scientist",
            d["seed"],
            d["policy"],
            accepted=int(d["ranking"]["selected"] is not None),
            diagnostic=sum(d["diagnostic"]),
            seconds=d["seconds"],
        )
    atomic(OUT / "evidence.json", raw)
    write("runs", rows)
    ix = np.array(list(product(range(5), repeat=5)))
    summary = []
    for task in sorted({r["task"] for r in rows}):
        group = [r for r in rows if r["task"] == task]
        ref = {
            "D0": "circuit_base",
            "D4": "circuit_base",
            "scientist": "fixed",
            "interaction": "pairs",
            "layers": "full",
            "priors": "uniform",
            "gates": "random",
        }.get(
            task,
            "failure"
            if task.startswith("gradient")
            else "scratch"
            if task.startswith("native")
            else "random",
        )
        for method in sorted({r["method"] for r in group}):
            m = sorted(
                [r for r in group if r["method"] == method], key=lambda r: r["seed"]
            )
            b = sorted(
                [r for r in group if r["method"] == ref], key=lambda r: r["seed"]
            )
            assert (
                [r["seed"] for r in m] == [r["seed"] for r in b] == [11, 23, 37, 53, 71]
            )
            for k in m[0]:
                if (
                    k == "seed"
                    or k not in b[0]
                    or not isinstance(m[0][k], (float, int))
                ):
                    continue
                x = np.array([r[k] for r in m], float)
                delta = x - np.array([r[k] for r in b])
                lo, hi = np.quantile(delta[ix].mean(1), [0.025, 0.975])
                summary.append(
                    {
                        "task": task,
                        "method": method,
                        "metric": k,
                        "average": x.mean(),
                        "reference": ref,
                        "difference": delta.mean(),
                        "lo": lo,
                        "hi": hi,
                    }
                )
    write("summary", summary)
    print(len(rows), len(summary))


if __name__ == "__main__":
    main()
