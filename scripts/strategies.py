import copy
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from head import repair

from reasonforge.core import Table, digest, environment
from reasonforge.data import World, world
from reasonforge.experiment import metrics
from reasonforge.explain import greedy
from reasonforge.memory import atomic, event, lock
from reasonforge.p3.domain import (
    Reason,
    dependence,
    failures,
    groups,
    mutable,
    order_budget,
    paired,
    project,
    reasons,
)
from reasonforge.p3.learn import Update, influence
from reasonforge.solver import Layers, exact
from reasonforge.training import checkpoint, network, quantize

ROOT = Path("artifacts/strategies_v1")
SEEDS = (11, 23, 37, 53, 71)


def cegis(
    d: World, w: Layers, train: np.ndarray, ids: np.ndarray
) -> tuple[np.ndarray | None, list]:
    old = exact(d.X, w).argmax(1)
    anchors = np.unique(train[old[train] == d.y[train]])
    target = np.unique(np.r_[anchors, ids])
    labels = {int(i): int(d.y[i]) for i in [*anchors[:4], ids[0]]}
    trace = []
    candidate = None
    for _ in range(3):
        r = repair(d.X, w, labels)
        trace.append({"labels": labels.copy(), **r})
        if r["status"] != "OPTIMAL":
            break
        new = copy.deepcopy(w)
        new[-1][0][1] += r["step"][:-1]
        new[-1][1][1] += r["step"][-1]
        candidate = exact(d.X, new).argmax(1)
        assert all(candidate[i] == c for i, c in labels.items())
        bad = target[candidate[target] != d.y[target]]
        trace[-1]["remaining"] = len(bad)
        if not len(bad):
            break
        for i in bad[:4]:
            labels[int(i)] = int(d.y[i])
    return candidate, trace


def fraction(rs: list[Reason], d: World, p: np.ndarray) -> list[int]:
    return [sum(not r.holds(d, p) for r in rs), len(rs)]


def evaluate(
    d: World,
    p: np.ndarray,
    old: np.ndarray,
    sets: dict,
    rs: list[Reason],
    all_rs: list[Reason],
    orig: np.ndarray,
) -> dict:
    score = metrics(d, p, sets, old)
    b = metrics(d, old, sets, old)
    t = Table(d.X, p)
    r = rs[0]
    check = t.check(d.X[r.sample], r.fixed, r.label)
    L4 = (
        score["independent"] > b["independent"]
        and score["iid"] >= b["iid"] - 0.02
        and not score["new_failures"]
    )
    masks = [d.mask, tuple(i for i in mutable(d) if i not in d.mask), mutable(d)]
    return {
        "L1": [int((p[orig] == d.y[orig]).sum()), len(orig)],
        "L2": check.model_dump(),
        "L3": [dependence(d, p, m) for m in masks],
        "L4": L4,
        "metrics": score,
        "table": t.id,
        "multi": fraction(rs, d, p),
        "complete": fraction(all_rs, d, p),
        "new_reason": greedy(t, r.sample),
        "new_label": int(p[r.sample]),
    }


def run_trial(task: str, seed: int, path: Path) -> None:
    boolean = task == "D0"
    d = world("D0" if boolean else "D1")
    base = Path(
        f"artifacts/pilot_v1/D0_planted_{seed}"
        if boolean
        else f"artifacts/f2_v1/{seed}"
    )
    info = json.loads(
        (base / ("evidence.json" if boolean else "results.json")).read_text()
    )
    sha = (
        json.loads((base / "done.json").read_text())["rows"][0]["model"]
        if boolean
        else info["arms"][0]["hash"]
    )
    assert digest((base / "I0.pt").read_bytes()) == sha
    data = np.load(base / "splits.npz")
    train, pool = data["train"], data["repair"]
    sets = {k: data[k] for k in ("iid", "independent", "reverse")}
    assert np.all(d.split[train] == "train") and np.all(d.split[pool] == "repair")
    assert all(np.all(d.split[idx] == "dev") for idx in sets.values())
    X, Y = torch.Tensor(d.X), torch.tensor(d.y)
    parent = network(X.shape[1], seed)
    parent.load_state_dict(torch.load(base / "I0.pt", weights_only=True))
    old = exact(d.X, quantize(parent)).argmax(1)
    j = info["sample"]
    samples = [j] + [int(i) for i in pool if i != j][:7]
    rs = reasons(d, old, samples)
    assert list(rs[0].fixed) == info["S"] and rs[0].label == info["class"]
    full = reasons(d, old, [j], True) if boolean else []
    orig = np.array(
        [a["rows"][1] for a in info["witnesses"]]
        if boolean
        else [
            b
            for a, b in next(
                a["attempts"]["I3"] for a in info["records"] if a["sample"] == j
            )
        ]
    )
    single = failures(d, old, rs[:1])
    multi = failures(d, old, rs)
    assert set(orig) <= set(single) <= set(multi)
    pairs = paired(d, old)
    contrast = paired(d, old, True)
    g = groups(d)
    score, cond = influence(parent, X, Y, train, multi)
    uniq = np.unique(train)
    top = uniq[np.argsort(-score[uniq], kind="stable")[:32]]
    rng = np.random.default_rng(seed)
    empty = np.array([], int)
    bank = {
        "continued": empty,
        "random": empty,
        "single": single,
        "multi": multi,
        "iterative": multi,
        "pair": empty,
        "contrastive_flip": empty,
        "representation": empty,
        "pair_ce": empty,
        "adversarial": empty,
        "influence": top,
        "random_up": rng.choice(uniq, 32, replace=False),
        "head": multi,
        "gradient": empty,
        "preserve": multi,
        "uniform": empty,
        "dro": empty,
        "hybrid": multi,
        "hybrid_no_ce": multi,
        "hybrid_no_grad": multi,
        "hybrid_no_pair": multi,
        "hybrid_no_keep": multi,
        "project": multi,
        "zero": empty,
    }
    if boolean:
        bank["complete"] = failures(d, old, full)
        bank["cegis"] = multi
        for cap in (1, 5, 20, 100, 500):
            for spread in (False, True):
                bank[f"budget_{cap}_{int(spread)}"] = order_budget(
                    multi, d.source, cap, spread, seed
                )
    atomic(
        path / "inputs.json",
        {
            "parent": sha,
            "seed": seed,
            "task": task,
            "reasons": list(map(asdict, rs)),
            "complete": list(map(asdict, full)),
            "orig": orig.tolist(),
            "pairs": pairs.tolist(),
            "contrast": contrast.tolist(),
            "condition": cond,
            "scores": score[uniq].tolist(),
            "train_unique": uniq.tolist(),
            "arms": {k: v.tolist() for k, v in bank.items()},
        },
    )
    rows = []
    aligned = (d.codes == 7 * d.y).astype(int)
    for arm, ids in [("base", empty), *bank.items()]:
        tick = time.perf_counter()
        net = copy.deepcopy(parent)
        trace: list = []
        curve: list = []
        checkpoint_hash = None
        pairset = contrast if arm == "contrastive_flip" else pairs
        event(path, arm, "STARTED", parent=sha)
        if arm == "project":
            p = project(d, old, ids)
        elif arm == "cegis":
            candidate, trace = cegis(d, quantize(net), train, ids)
            atomic(path / "cegis.json", trace)
            if candidate is None:
                event(path, arm, "UNRESOLVED", trace=trace)
                continue
            p = candidate
        else:
            if arm == "zero":
                with torch.no_grad():
                    net[0].weight[:, list(mutable(d))] = 0
            elif arm != "base":
                update = Update(net, X, Y, train, g, seed, arm == "head")
                for k in range(3 if arm == "iterative" else 1):
                    update.fit(
                        arm,
                        ids,
                        pairset,
                        rs[0].fixed,
                        20 if arm == "iterative" else 60,
                        aligned,
                    )
                    if arm == "iterative":
                        temp = exact(d.X, quantize(net)).argmax(1)
                        current = reasons(d, temp, samples)
                        ids = failures(d, temp, current)
                        ck = path / f"round{k + 1}.pt"
                        checkpoint(net, ck)
                        trace.append(
                            {
                                "round": k + 1,
                                "model": digest(ck.read_bytes()),
                                "reasons": list(map(asdict, current)),
                                "next": ids.tolist(),
                                "audit": evaluate(d, temp, old, sets, rs, full, orig),
                            }
                        )
                        if not len(ids):
                            break
                curve = update.curve
            target = path / f"{arm}.pt"
            checkpoint(net, target)
            checkpoint_hash = digest(target.read_bytes())
            p = exact(d.X, quantize(net)).argmax(1)
        elapsed = time.perf_counter() - tick
        result = evaluate(d, p, old, sets, rs, full, orig)
        np.save(path / f"{arm}.npy", p)
        row = {
            "task": task,
            "seed": seed,
            "arm": arm,
            "parent": sha,
            "model": checkpoint_hash,
            "seconds": elapsed,
            "updates": len(curve),
            "n": len(ids),
            "sources": len(np.unique(d.source[ids])),
            "trace": trace,
            **result,
        }
        atomic(path / f"{arm}.json", {"row": row, "curve": curve})
        event(path, arm, "EVALUATED", table=result["table"])
        rows.append(row)
    atomic(
        path / "done.json",
        {
            "rows": rows,
            "hashes": {
                p.name: digest(p.read_bytes())
                for p in path.iterdir()
                if p.suffix in (".pt", ".json", ".npy")
            },
        },
    )
    print(task, seed, len(rows), len(multi), len(single), len(full), flush=True)


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with lock(ROOT):
        manifest = ROOT / "manifest.json"
        src = {
            str(f): digest(f.read_bytes())
            for f in [
                Path(__file__),
                Path("scripts/head.py"),
                *Path("src").rglob("*.py"),
            ]
        }
        if manifest.exists():
            if json.loads(manifest.read_text())["src"] != src:
                raise ValueError("frozen campaign")
        else:
            atomic(
                manifest,
                {
                    "environment": environment(),
                    "src": src,
                    "commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], text=True
                    ).strip(),
                },
            )
        for seed in SEEDS:
            for task in ("D0", "F2"):
                folder = ROOT / f"{task}_{seed}"
                if (folder / "done.json").exists():
                    for name, h in json.loads((folder / "done.json").read_text())[
                        "hashes"
                    ].items():
                        assert digest((folder / name).read_bytes()) == h
                    continue
                if folder.exists():
                    folder.rename(ROOT / f"failure_{task}_{seed}_{time.time_ns()}")
                folder.mkdir()
                try:
                    run_trial(task, seed, folder)
                except Exception as e:
                    event(folder, task, "ERROR", error=repr(e))
                    raise


if __name__ == "__main__":
    main()
