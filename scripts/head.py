"""Finite dyadic last-layer optimization (I12 pilot)."""

import json
import time
from pathlib import Path

import numpy as np
import torch
import z3

from reasonforge.core import Table, digest
from reasonforge.data import world
from reasonforge.experiment import metrics
from reasonforge.memory import atomic, lock
from reasonforge.solver import SCALE, Layers, exact
from reasonforge.training import network, quantize


def repair(
    X: np.ndarray, layers: Layers, labels: dict[int, int], cap: int = 4096
) -> dict:
    if len(layers) != 3 or not labels:
        raise ValueError("three-layer MLP and constraints required")
    h = np.maximum(exact(X, layers[:2]), 0)
    logits = exact(X, layers)
    vs = [z3.Int(f"dw{i}") for i in range(h.shape[1] + 1)]
    norm = z3.Sum([z3.If(v >= 0, v, -v) for v in vs])
    solver = z3.Solver()
    solver.set(timeout=2000)
    for j, c in labels.items():
        if not 0 <= j < len(X) or c not in (0, 1):
            raise ValueError("invalid constraint")
        margin = (
            int(logits[j, 1])
            - int(logits[j, 0])
            + z3.Sum([int(a) * v for a, v in zip([*h[j], SCALE**2], vs)])
        )
        solver.add(margin > 0 if c else margin <= 0)
    trace = []
    lo, hi = -1, cap
    best = None
    while hi - lo > 1 or best is None:
        mid = hi if best is None else (lo + hi) // 2
        solver.push()
        solver.add(norm <= mid)
        status = solver.check()
        trace.append([mid, str(status), digest(solver.sexpr())])
        if status == z3.unknown:
            return {
                "status": "UNKNOWN",
                "trace": trace,
                "detail": solver.reason_unknown(),
            }
        if status == z3.unsat:
            if best is None:
                return {"status": "INFEASIBLE_WITHIN_CAP", "trace": trace}
            lo = mid
        else:
            m = solver.model()
            best = [m.eval(v).as_long() for v in vs]
            hi = sum(map(abs, best))
        solver.pop()
    return {"status": "OPTIMAL", "step": best, "l1": hi, "trace": trace}


def main() -> None:
    d = world("D0")
    root = Path("artifacts/head_v1")
    with lock(root):
        for p in sorted(Path("artifacts/pilot_v1").glob("D0_planted_*")):
            path = root / (p.name + ".json")
            if path.exists():
                continue
            tick = time.perf_counter()
            e = json.loads((p / "evidence.json").read_text())
            rows = json.loads((p / "done.json").read_text())["rows"]
            assert digest((p / "I0.pt").read_bytes()) == rows[0]["model"]
            net = network(12, 0)
            net.load_state_dict(torch.load(p / "I0.pt", weights_only=True))
            layers = quantize(net)
            old = exact(d.X, layers).argmax(1)
            idx = np.load(p / "splits.npz")
            anchors = list(
                dict.fromkeys(int(i) for i in idx["train"] if old[i] == d.y[i])
            )[:32]
            labels = {
                i: int(d.y[i]) for i in anchors + [w["rows"][1] for w in e["witnesses"]]
            }
            result = repair(d.X, layers, labels)
            result.update(
                parent=rows[0]["model"],
                labels=labels,
                seed=rows[0]["seed"],
                i3_new=len(rows[3]["new_failures"]),
                solver=z3.get_version_string(),
            )
            if result["status"] == "OPTIMAL":
                w, b = layers[-1]
                w[1] += result["step"][:-1]
                b[1] += result["step"][-1]
                pred = exact(d.X, layers).argmax(1)
                assert all(pred[j] == c for j, c in labels.items())
                t = Table(d.X, pred)
                target = t.check(d.X[e["sample"]], tuple(e["S"]), e["class"])
                assert target.status == "REFUTED"
                score = metrics(
                    d, pred, {k: idx[k] for k in ("iid", "independent", "reverse")}, old
                )
                ok = (
                    score["iid"] >= rows[0]["iid"] - 0.02
                    and (
                        score["independent"] > rows[0]["independent"]
                        or score["worst"] > rows[0]["worst"]
                    )
                    and not score["new_failures"]
                )
                result.update(
                    table=t.id, target=target.model_dump(), metrics=score, accepted=ok
                )
            result["seconds"] = time.perf_counter() - tick
            atomic(path, result)
            print(
                p.name,
                result["status"],
                result.get("l1"),
                result.get("accepted"),
                result.get("metrics", {}).get("independent"),
                result.get("metrics", {}).get("new_failures"),
                flush=True,
            )


if __name__ == "__main__":
    main()
