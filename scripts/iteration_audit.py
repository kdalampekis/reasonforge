"""Recompute outcomes and write compact public development evidence."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch
from local_science import acquire
from stress import CONDITIONS, TOOLS
from value_study import deep
from vision_probe import embed
from vision_train import ROOT, SEEDS, TASKS, dataset, model

from reasonforge.core import bits, digest, environment
from reasonforge.data import world
from reasonforge.discovery.search import edits
from reasonforge.lab.operators import checked_summary
from reasonforge.memory import atomic
from reasonforge.solver import exact
from reasonforge.training import quantize

OUT = Path("results/iteration")


def read(path):
    return json.loads(Path(path).read_text())


def save(name, rows):
    with (OUT / f"{name}.csv").open("w") as f:
        w = csv.DictWriter(
            f,
            fieldnames=sorted(set().union(*(r.keys() for r in rows))),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(rows)


def audit_values():
    discoveries = []
    witnesses = []
    fits = []
    for s in SEEDS:
        root = Path(f"artifacts/value_v6/{s}")
        d = read(root / "done.json")
        a = np.load(f"artifacts/acquire_v4/majority_{s}/inputs.npz")
        x = bits(14)[:, a["perm"]]
        masks = edits(14, 3)
        ids = np.arange(len(x))
        y = ((ids & 3) == 3) | ((ids & 12) == 12)
        dev = world("D0").split[ids % 256] == "dev"
        first = (np.array([int(i & 1792).bit_count() for i in ids]) >= 2) != y
        second = (np.array([int(i & 14336).bit_count() for i in ids]) >= 2) != y
        tests = [
            first & ~second,
            ~first & second,
            first == (((ids >> 6) & 1) != y),
            np.array([int(i >> 8).bit_count() % 2 for i in ids]) != y,
        ]
        net = deep(s)
        for row in d["transfer"]["results"]:
            net.load_state_dict(
                torch.load(root / (row["arm"] + ".pt"), weights_only=True)
            )
            p = exact(x, quantize(net)).argmax(1)
            if row["arm"] == "parent":
                parent = p
            assert row["unseen"] == [
                float((p[t & dev] == y[t & dev]).mean()) for t in tests
            ]
            assert int(((p != y) & (parent == y) & dev).sum()) == row["lost"]
            fits.append(
                {
                    "seed": s,
                    "method": row["arm"],
                    "worst": row["worst"],
                    "lost": row["lost"],
                    "aligned": row["aligned"],
                    **dict(
                        zip(("first", "second", "nuisance", "parity"), row["unseen"])
                    ),
                }
            )
        for arch, p in [("archived", a["old"]), ("deep", parent)]:
            item = d[arch]
            for name, (hits, valid, expected, flips) in item["totals"].items():
                discoveries.append(
                    {
                        "seed": s,
                        "architecture": arch,
                        "method": name,
                        "hits": hits,
                        "valid": valid,
                        "expected": expected,
                        "flips": flips,
                    }
                )
            for i, r in enumerate(item["rows"]):
                b = a["ball"][i]
                assert r["source"] == b[0] and p[b[0]] == y[b[0]]
                bad = masks[p[b] != y[b[0]]]
                assert np.all(bad & r["keep"])
                for m in r["minimal"]:
                    assert m in bad and np.sum((bad & m) == bad) == 1
                assert r["selected"]["minimal"] == r["selected"]["formal"]
                for key in ("margin", "formal"):
                    e = r[key]
                    assert e["target"] == b[r["selected"][key]]
                    assert ((x[e["target"]] ^ x[b[0]]) @ (1 << np.arange(14))) == e[
                        "mask"
                    ]
                    assert bool(p[e["target"]] != y[b[0]]) == e["flip"]
                f = r["formal"]
                if f["flip"] and f["source_changes"] == 0:
                    target = r["margin"]["target"]
                    assert y[f["target"]] == y[b[0]] != y[target]
                    assert p[target] == y[target]
                    assert r["margin"]["signed"] < f["signed"]
                    assert f["minimal"] and not r["margin"]["minimal"]
                    witnesses.append(
                        {
                            "seed": s,
                            "architecture": arch,
                            "source": r["source"],
                            "original_label": int(y[b[0]]),
                            "formal_label": int(y[f["target"]]),
                            "margin_label": int(y[target]),
                            "keep": r["keep"],
                            "minima": len(r["minimal"]),
                            "valid_minima": r["valid_minimal"],
                            **{
                                k + "_" + j: v
                                for k in ("formal", "margin")
                                for j, v in r[k].items()
                            },
                        }
                    )
    save("discovery", discoveries)
    save("witnesses", witnesses)
    save("transfer", fits)


def audit_agents():
    rows = []
    for s in SEEDS:
        old = np.load(f"artifacts/acquire_v4/majority_{s}/inputs.npz")["old"]
        expected = np.mean(
            [sum(e[-1] for e in acquire(s, t, g)) for t in TOOLS for g in [True, False]]
        )
        for c, p in product(CONDITIONS, ("random", "heuristic", "single")):
            folder = Path(f"artifacts/stress_v6/{c}/{p}/{s}")
            a = read(folder / "record.json")
            assert (
                checked_summary(folder / "lab/summary.json").model_dump(mode="json")
                == a["ranking"]
            )
            assert a["calls"] == 18
            for u, v, valid, hit in a["events"]:
                label = int(u & 3 == 3 or u & 12 == 12)
                assert (
                    old[u] == label
                    and (u % 256 == v % 256) == valid
                    and bool(valid and old[v] != label) == hit
                )
            assert a["hits"] == sum(e[-1] for e in a["events"])
            tokens = np.zeros(2, int)
            if p == "single":
                for i in range(1, 10):
                    packet = json.loads(read(folder / f"request_{i}.json")["prompt"])
                    resp = read(folder / f"response_{i}.json")
                    choice = json.loads(resp["response"])["action"]
                    assert choice in packet["choices"]
                    if i <= 3:
                        assert choice == a[["tool", "check", "decision"][i - 1]]
                    tokens += [resp["prompt_eval_count"], resp["eval_count"]]
            rows.append(
                {
                    "seed": s,
                    "method": p,
                    "condition": c,
                    "hits": a["hits"],
                    "expected_random": expected,
                    "diagnostic": sum(a["diagnostic"]),
                    "support": int(a["correct"]),
                    "accepted": int(bool(a["ranking"]["selected"])),
                    "tool": a["tool"],
                    "gate": a["check"],
                    "input": tokens[0],
                    "output": tokens[1],
                    "seconds": a["seconds_total"],
                    "interventions": " ".join(
                        i["method"] for i in a["ranking"]["evaluated"]
                    ),
                }
            )
    save("agents", rows)


def verify_masks(a):
    flips = a["codes"] != a["codes"][:, 0, None]
    k = a["keep"]
    for j in range(16):
        sub = [t for t in range(j) if t & j == t]
        minimal = flips[:, j] & ~flips[:, sub].any(1)
        assert np.array_equal(minimal, (a["minimal"] >> j) & 1)
        assert (k[flips[:, j]] & j).all()
    for bit in (1, 2, 4, 8):
        smaller = k & ~bit
        assert (
            (flips & ((smaller[:, None] & np.arange(16)) == 0)).any(1)
            == ((k & bit) > 0)
        ).all()


def source_ci(pred, g):
    # Paired bootstrap of a minimum taken after averaging correctness across seeds.
    rng = np.random.default_rng(711)
    result = {}
    for name, a in pred.items():
        d = np.stack([np.mean(pred["parent"], 0), np.mean(a, 0)])
        means = []
        draws = []
        for i in range(4):
            b = d[:, g == i]
            means.append(b.mean(1))
            draws.append(
                b[:, rng.integers(b.shape[1], size=(5000, b.shape[1]))].mean(2)
            )
        delta = np.diff(np.min(means, axis=0))[0]
        lo, hi = np.quantile(np.diff(np.min(draws, axis=0), axis=0), [0.025, 0.975])
        result[name] = [float(delta), float(lo), float(hi)]
    return result


def audit_vision(task):
    x, y, (_, rep, dev), g = dataset(task)
    label = y[dev].numpy()
    group = 2 * label + g[dev] if task == "waterbirds" else label
    rows = []
    diagnostics = []
    all_pred: dict = {}
    for s in SEEDS:
        name = f"{task}_{s}"
        base = ROOT / name
        root = Path("artifacts/probes_v6") / name
        stats = read(base / "base.json")
        assert (
            digest((base / "base.pt").read_bytes())
            == stats["sha"]
            == read(root / "done.json")["parent"]
        )
        net = model(task)
        net.load_state_dict(torch.load(base / "base.pt", weights_only=True))
        net.eval()
        features = embed(net[:-1], x[dev])
        a = np.load(root / "probes.npz")
        assert np.array_equal(rep, a["rep"]) and np.array_equal(dev, a["dev"])
        verify_masks(a)
        assert (y[rep] == y[rep[a["donor"]]]).all()
        for j in range(16):
            z = x[rep[:8]].clone()
            for b in range(4):
                if j >> b & 1:
                    r, c = 16 * (b // 2), 16 * (b % 2)
                    z[:, :, r : r + 16, c : c + 16] = 128 / 255
            assert np.array_equal(embed(net, z).argmax(1).numpy(), a["codes"][:8, j])
        assoc = read(root / "done.json")["assoc"]
        diag = {
            "seed": s,
            "task": task,
            "train_last100": float(np.mean(stats["curve"][-100:], 0)[1]),
            "fit_seconds": stats["seconds"],
            "probe_seconds": read(root / "done.json")["seconds"],
            "n": len(rep),
            "sensitive": float((a["minimal"] > 0).mean()),
            "outer_flip": float((a["swap"][0] != a["codes"][:, 0]).mean()),
            "inner_flip": float((a["swap"][1] != a["codes"][:, 0]).mean()),
            **{"minority_" + k: v for k, v in assoc.items()},
        }
        paths = [root]
        if task == "waterbirds":
            other = Path(f"artifacts/context_v6/{s}")
            paths.append(other)
            log = read(other / "done.json")
            diag["context_seconds"] = log["seconds"]
            for k, v in log["assoc"].items():
                diag[k + "_place_balanced"] = float(np.mean(v["place_by_group"]))
                diag[k + "_error_same"], diag[k + "_error_conflict"] = v[
                    "error_by_conflict"
                ]
                diag[k + "_verified"] = len(v["intact_failures"])
                diag[k + "_conflicts"] = v["conflicts"]
        diagnostics.append(diag)
        for path in paths:
            saved = np.load(path / "pred.npz")
            for r in read(path / "done.json")["rows"]:
                key = r["method"]
                state = torch.load(path / f"{key}.pt", weights_only=True)
                pred = embed_linear(features, state)
                assert np.array_equal(pred, saved[key])
                ok = pred == label
                if key == "parent":
                    was = ok
                assert (
                    ok.mean() == r["accuracy"] and int((was & ~ok).sum()) == r["lost"]
                )
                assert [float(ok[group == i].mean()) for i in np.unique(group)] == r[
                    "groups"
                ]
                all_pred.setdefault(key, []).append(ok)
                rows.append(
                    {
                        "seed": s,
                        "task": task,
                        "method": key,
                        "accuracy": r["accuracy"],
                        "worst": r["worst"],
                        "lost": r["lost"],
                        "balanced": float(
                            np.mean([ok[label == j].mean() for j in np.unique(label)])
                        ),
                        **{f"group{i}": v for i, v in enumerate(r["groups"])},
                    }
                )
        print(task, s, flush=True)
    if task == "waterbirds":
        atomic(OUT / "image_bootstrap.json", source_ci(all_pred, group))
    save(task, rows)
    save(task + "_diagnostics", diagnostics)


def embed_linear(h, state):
    return (
        torch.cat(
            [
                torch.nn.functional.linear(z, state["weight"], state["bias"])
                for z in h.split(128)
            ]
        )
        .argmax(1)
        .numpy()
    )


def summaries():
    rows = []
    indices = np.array(list(product(range(5), repeat=5)))
    for task in (*TASKS, "transfer"):
        with (OUT / f"{task}.csv").open() as f:
            data = list(csv.DictReader(f))
        for metric in (
            ("accuracy", "balanced", "worst", "lost")
            if task != "transfer"
            else ("worst", "lost", "aligned", "first", "second", "nuisance", "parity")
        ):

            def values(method, data=data, metric=metric):
                group = sorted(
                    (int(d["seed"]), float(d[metric]))
                    for d in data
                    if d["method"] == method
                )
                assert tuple(i for i, _ in group) == SEEDS
                return np.array([x for _, x in group])

            for m in sorted({d["method"] for d in data}):
                v = values(m)
                for base in (
                    ("parent", "uniform") if task == "transfer" else ("parent", "class")
                ):
                    delta = v - values(base)
                    lo, hi = np.quantile(delta[indices].mean(1), [0.025, 0.975])
                    rows.append(
                        {
                            "task": task,
                            "method": m,
                            "metric": metric,
                            "mean": v.mean(),
                            "sd": v.std(ddof=1),
                            "reference": base,
                            "delta": delta.mean(),
                            "lo": lo,
                            "hi": hi,
                        }
                    )
    save("summary", rows)


if __name__ == "__main__":
    import sys

    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    for task in sys.argv[1:]:
        if task == "tools":
            audit_values()
            audit_agents()
        elif task == "finish":
            summaries()
            hashes = {}
            for study in ("vision", "probes", "context", "stress", "value"):
                for f in Path(f"artifacts/{study}_v6").rglob("*"):
                    if f.suffix in (".pt", ".json", ".jsonl", ".npz", ".db"):
                        hashes[str(f)] = digest(f.read_bytes())
            atomic(OUT / "hashes.json", hashes)
            atomic(OUT / "environment.json", environment())
        elif task in TASKS:
            audit_vision(task)
        else:
            raise ValueError(task)
