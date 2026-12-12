import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from fetch_idx import read
from geometry_study import load_case
from images import model, paint, scores
from torch import nn
from torch.nn import functional as F
from transfer import admissions

from reasonforge.core import digest
from reasonforge.data import world
from reasonforge.lab.operators import checked_summary
from reasonforge.lab.patches import integer_scores
from reasonforge.memory import atomic
from reasonforge.p3.changes import partition
from reasonforge.regions.bench import frontier
from reasonforge.solver import exact
from reasonforge.training import network, quantize

OUT = Path("results/regions")
SEEDS = [11, 23, 37, 53, 71]


def get(path):
    return json.loads(path.read_text())


def load(net, path, r):
    assert digest(path.read_bytes()) == r["sha"]
    net.load_state_dict(torch.load(path, weights_only=True))
    return net


def replay(path, d, raw, y):
    seed = d["seed"]
    if "task" not in d:
        c = load_case(seed)
        for r in d["rows"]:
            a = r["method"]
            net = (
                network(12, seed)
                if a != "skip"
                else nn.Sequential(
                    nn.Linear(12, 18),
                    nn.ReLU(),
                    nn.Linear(18, 10),
                    nn.ReLU(),
                    nn.Linear(10, 2),
                )
            )
            load(net, path / f"{a}.pt", r)
            p = exact(c.d.X, quantize(net)).argmax(1)
            audit = np.load(path / f"{a}.npz")
            assert np.array_equal(p, audit["pred"]) and np.array_equal(
                partition(c.old, p, c.d.y), audit["category"]
            )
            assert np.array_equal(audit["reasons"][:, 0], np.flatnonzero(p != c.old))
            r["accuracy"] = r["metrics"]["independent"]
        return
    task = d["task"]
    if task in ("mnist", "fashion"):
        aux = get(Path("artifacts/regions_v3") / path.name / "recheck.json")
        meta = get(Path("artifacts/images_v1") / path.name / "done.json")
        ids = meta["sources"]["dev"]
        assert not set(ids).intersection(d["sources"])
        x = F.pad(torch.Tensor(raw[ids][:, None]) / 255, (2, 2, 2, 2))
        b = torch.tensor(y[ids], dtype=torch.long)
        for r in d["rows"]:
            a = r["method"]
            net = load(model("cnn"), path / f"{a}.pt", r)
            p = np.stack(
                [
                    scores(net, paint(x, torch.full_like(b, i))).argmax(1).numpy()
                    for i in range(8)
                ]
            )
            assert np.array_equal(p, np.load(path / f"{a}.npz")["pred"])
            assert r["robust"] == float((p == b.numpy()).all(0).mean())
            for record in aux["rows"]:
                if record["method"] == a:
                    r["certified"] = record["region_correct"] / record["region_total"]
                    r["region_correct"] = record["region_correct"]
                    r["disagree"] = record["disagree"]
        return
    tab = task == "admissions"
    domain = admissions() if tab else world("D1")
    for r in d["rows"]:
        a = r["method"]
        net = (
            network(10, seed)
            if tab
            else nn.Sequential(
                nn.Conv2d(1, 8, 3, padding=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(512, 2),
            )
        )
        load(net, path / f"{a}.pt", r)
        p = (
            exact(domain.X, quantize(net)).argmax(1)
            if tab
            else np.concatenate(
                [
                    integer_scores(net, b)
                    for b in torch.Tensor(domain.X).reshape(-1, 1, 8, 8).split(256)
                ]
            ).argmax(1)
        )
        assert np.array_equal(p, np.load(path / f"{a}.npy"))
        for i, j, *_ in r["witnesses"]:
            assert (
                p[i] != p[j]
                and domain.source[i] == domain.source[j]
                and domain.y[i] == domain.y[j]
            )
        r["edge_count"] = sum(r["edges"])


def write(name, rows):
    with (OUT / f"{name}.csv").open("w") as f:
        w = csv.DictWriter(
            f,
            lineterminator="\n",
            fieldnames=sorted(set().union(*(r.keys() for r in rows))),
        )
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    ix = np.array(list(product(range(5), repeat=5)))
    hist = []
    summaries = []
    screens = []
    for name, expected in (
        ("boolean", 5),
        ("transfer", 20),
        ("regions", 10),
        ("eight", 10),
    ):
        files = sorted(Path(f"artifacts/{name}_v3").glob("*/done.json"))
        assert len(files) == expected
        data = {}
        for f in files:
            d = get(f)
            task = d.get("task", "boolean")
            seed = d["seed"]
            if name == "eight" and task not in data:
                data[task] = read(task)
            if name == "regions":
                if task not in data:
                    data[task] = read(task)
                screen = get(f.parent / "recheck.json")["screen"]
                screens.append(
                    {
                        "task": task,
                        "seed": seed,
                        "vary": screen["vary"],
                        "errors": screen["correct_to_wrong"],
                    }
                )
            replay(f.parent, d, *data.get(task, (None, None)))
            for r in d["rows"]:
                r.pop("curve", None)
                hist.append(dict(seed=seed, task=task, **r))
        print(name, "replayed", flush=True)
    for task in sorted({r["task"] for r in hist}):
        group = [r for r in hist if r["task"] == task]
        methods = sorted({r["method"] for r in group})

        def values(a, k, group=group):
            rows = sorted(
                [r for r in group if r["method"] == a], key=lambda r: r["seed"]
            )
            assert [r["seed"] for r in rows] == SEEDS
            return np.array([r[k] for r in rows], dtype=float)

        for m in methods:
            ref = {"boolean": "teacher", "mnist": "failure", "fashion": "failure"}.get(
                task, "continued"
            )
            if m.endswith("8"):
                ref = "failure8"
            sample = next(r for r in group if r["method"] == m)
            row = {"task": task, "method": m, "reference": ref}
            for k in sample:
                if k == "seed" or not isinstance(sample[k], (float, int)):
                    continue
                v = values(m, k)
                diff = v - values(ref, k)
                lo, hi = np.quantile(diff[ix].mean(1), [0.025, 0.975])
                row.update(
                    {
                        k: float(v.mean()),
                        k + "_diff": float(diff.mean()),
                        k + "_lo": float(lo),
                        k + "_hi": float(hi),
                    }
                )
            summaries.append(row)
        for seed in SEEDS:
            parts = [r for r in group if r["seed"] == seed]
            sets = [parts] if task != "boolean" else [parts[:11], parts[11:]]
            for subset in sets:
                front = frontier(
                    [(r.get("reverse", r.get("accuracy")), r["drift"]) for r in subset]
                )
                for i, r in enumerate(subset):
                    r["pareto"] = int(i in front)
    write("runs", hist)
    write("summary", summaries)
    write("screens", screens)
    bench = get(OUT / "benchmark.json")
    assert len(bench) == 20
    for r in bench:
        root = Path("artifacts/benchmark_v3")
        assert (
            digest((root / f"{r['policy']}_{r['seed']}.pt").read_bytes())
            == r["tasks"]["AG9"]["sha"]
        )
        assert any(
            checked_summary(f).model_dump(mode="json") == r["tasks"]["AG10"]["ranking"]
            for f in (root / r["policy"]).glob("*/summary.json")
        )
    files = [
        p
        for name in ("boolean", "regions", "transfer", "eight", "benchmark")
        for p in Path(f"artifacts/{name}_v3").rglob("*")
        if p.suffix in (".json", ".jsonl", ".pt", ".npz", ".npy")
    ]
    atomic(OUT / "hashes.json", {str(p): digest(p.read_bytes()) for p in files})
    print(len(hist), len(files))


if __name__ == "__main__":
    main()
