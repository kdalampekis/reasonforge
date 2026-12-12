"""Same-source D0 family comparison and real-box verifier."""

import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import z3
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from torch import nn

from reasonforge.core import Table, digest
from reasonforge.data import world
from reasonforge.experiment import metrics
from reasonforge.explain import greedy, independence
from reasonforge.memory import atomic, lock
from reasonforge.solver import Layers, encode, exact
from reasonforge.training import checkpoint, fit, network, quantize


def real_box(
    w: Layers, x: np.ndarray, S: tuple[int, ...], c: int, ms: int = 2000
) -> dict:
    if (
        not np.isin(x, [0, 1]).all()
        or c not in (0, 1)
        or not set(S) <= set(range(len(x)))
    ):
        raise ValueError("box")
    z = [z3.Real(f"r{i}") for i in range(len(x))]
    s = z3.Solver()
    s.set(timeout=ms)
    s.add(*[z3.And(v >= 0, v <= 1) for v in z])
    s.add(*[z[i] == int(x[i]) for i in S])
    s.add(encode(z, w) != bool(c))
    info = {"query": digest(s.sexpr()), "ms": ms, "version": z3.get_version_string()}
    start = time.perf_counter()
    r = s.check()
    info["seconds"] = time.perf_counter() - start
    if r == z3.unknown:
        return {**info, "status": "UNKNOWN", "detail": s.reason_unknown()}
    if r == z3.unsat:
        return {**info, "status": "PROVED"}
    m = s.model()
    witness = [m.eval(v).as_fraction() for v in z]
    assert all(0 <= v <= 1 for v in witness) and all(witness[i] == int(x[i]) for i in S)
    a = witness
    for k, (W, b) in enumerate(w):
        a = [
            sum((int(v) * u for v, u in zip(row, a)), Fraction(int(q) * 256**k))
            for row, q in zip(W, b)
        ]
        if k < len(w) - 1:
            a = [max(Fraction(0), v) for v in a]
    if int(a[1] > a[0]) == c:
        raise RuntimeError("rational replay")
    return {**info, "status": "REFUTED", "witness": list(map(str, witness))}


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = world("D0")
    root = Path("artifacts/coverage_v1")
    with lock(root):
        for seed in (11, 23, 37, 53, 71):
            path = root / str(seed)
            if (path / "done.json").exists():
                continue
            path.mkdir()
            parent = Path(f"artifacts/pilot_v1/D0_planted_{seed}")
            e = json.loads((parent / "evidence.json").read_text())
            j = e["sample"]
            idx = np.load(parent / "splits.npz")
            train = idx["train"]
            sets = {k: idx[k] for k in ("iid", "independent", "reverse")}
            rows = []
            for kind in ("mlp", "linear", "tree", "forest"):
                start = time.perf_counter()
                curve = []
                if kind in ("mlp", "linear"):
                    torch.manual_seed(seed)
                    if kind == "mlp":
                        net = network(12, seed)
                        net.load_state_dict(
                            torch.load(parent / "I0.pt", weights_only=True)
                        )
                    else:
                        net = nn.Sequential(nn.Linear(12, 2))
                        curve = fit(
                            net,
                            torch.Tensor(d.X),
                            torch.tensor(d.y),
                            train,
                            idx["iid"],
                            seed,
                            40,
                        )
                    checkpoint(net, path / f"{kind}.pt")
                    w = quantize(net)
                    p = exact(d.X, w).argmax(1)
                else:
                    model = (
                        DecisionTreeClassifier(
                            max_depth=6, min_samples_leaf=5, random_state=seed
                        )
                        if kind == "tree"
                        else RandomForestClassifier(
                            n_estimators=20, max_depth=5, random_state=seed, n_jobs=1
                        )
                    )
                    model.fit(d.X[train], d.y[train])
                    p = model.predict(d.X)
                    trees = model.estimators_ if kind == "forest" else [model]
                    np.savez(
                        path / f"{kind}.npz",
                        **{
                            f"{i}_{k}": getattr(tree.tree_, k)
                            for i, tree in enumerate(trees)
                            for k in (
                                "children_left",
                                "children_right",
                                "feature",
                                "threshold",
                                "value",
                            )
                        },
                    )
                t = Table(d.X, p)
                S = greedy(t, j)
                if kind == "mlp":
                    assert S == tuple(e["S"])
                row = {
                    "seed": seed,
                    "kind": kind,
                    "metrics": metrics(d, p, sets, p),
                    "sample": j,
                    "reason": S,
                    "label": int(p[j]),
                    "table": t.id,
                    "dependence": independence(t, d.mask),
                    "seconds": time.perf_counter() - start,
                    "curve": curve,
                }
                if kind in ("mlp", "linear"):
                    row["real"] = real_box(w, d.X[j], S, int(p[j]))
                np.save(path / f"{kind}.npy", p)
                rows.append(row)
            atomic(path / "done.json", rows)
            print(
                seed,
                [
                    (
                        r["kind"],
                        r["metrics"]["independent"],
                        r.get("real", {}).get("status"),
                    )
                    for r in rows
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
