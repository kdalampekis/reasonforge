import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from reasonforge.core import Table, digest, environment
from reasonforge.data import world
from reasonforge.experiment import metrics
from reasonforge.explain import greedy
from reasonforge.lab.constraints import head_cegis, incompatible
from reasonforge.lab.geometry import Case, diagnose, fit_case
from reasonforge.memory import atomic, lock
from reasonforge.p3.changes import Cubes, explain_changes, partition
from reasonforge.p3.domain import Reason, dependence, mutable
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize

ARMS = [
    "continued",
    "single",
    "complete",
    "balanced",
    "multi",
    "anchor_ce",
    "legitimate",
    "distill",
    "hard",
    "head",
    "partial",
    "early",
    "rank1",
    "rank2",
    "projected",
    "null",
    "targeted",
    "influence",
    "up_random",
    "contrast",
    "representation",
    "keep_0.01",
    "keep_0.1",
    "keep_1",
    "keep_10",
    "combo_0.1_0.1_0",
    "combo_1_0.1_0",
    "combo_1_1_0",
    "combo_1_1_1",
    "combo_1_1_10",
]


def load_case(seed: int) -> Case:
    p = Path(f"artifacts/pilot_v1/D0_planted_{seed}")
    a = json.loads(Path(f"artifacts/strategies_v1/D0_{seed}/inputs.json").read_text())
    net = network(12, seed)
    if digest((p / "I0.pt").read_bytes()) != a["parent"]:
        raise ValueError("parent")
    net.load_state_dict(torch.load(p / "I0.pt", weights_only=True))
    t = a["reasons"][0]
    pools = {k: np.array(a["arms"][k]) for k in ("single", "multi", "complete")}
    pools["balanced"] = pools["complete"]
    return Case(
        world("D0"),
        net,
        np.load(p / "splits.npz")["train"],
        seed,
        Reason(t["sample"], tuple(t["fixed"]), t["label"]),
        pools,
    )


def main() -> None:
    root = Path("artifacts/geometry_v2")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with lock(root):
        for seed in (11, 23, 37, 53, 71):
            out = root / str(seed)
            if (out / "done.json").exists():
                continue
            out.mkdir()
            case = load_case(seed)
            d = case.d
            idx = np.load(f"artifacts/pilot_v1/D0_planted_{seed}/splits.npz")
            sets = {k: idx[k] for k in ("iid", "independent", "reverse")}
            base = metrics(d, case.old, sets, case.old)
            before = Cubes(case.old)
            diagnostic = diagnose(case)
            solver = head_cegis(case)
            atomic(
                out / "analysis.json",
                {
                    "diagnosis": diagnostic,
                    "solver": solver,
                    "rules": [asdict(r) for r in case.rules],
                    "conflict": incompatible(0, 256, d.source),
                    "base": base,
                },
            )
            rows = []
            for arm in ARMS:
                tick = time.perf_counter()
                net, trace = fit_case(case, arm)
                seconds = time.perf_counter() - tick
                path = out / f"{arm}.pt"
                checkpoint(net, path)
                pred = exact(d.X, quantize(net)).argmax(1)
                t = Table(d.X, pred)
                target = case.target
                proof = t.check(d.X[target.sample], target.fixed, target.label)
                score = metrics(d, pred, sets, case.old)
                changed, counts = explain_changes(before, pred, d.y)
                np.savez_compressed(
                    out / f"{arm}.npz",
                    category=partition(case.old, pred, d.y),
                    reasons=changed,
                    pred=pred,
                )
                distance = (
                    sum(
                        float((u.detach() - v.detach()).square().sum())
                        for u, v in zip(net.parameters(), case.parent.parameters())
                    )
                    ** 0.5
                )
                r = {
                    "seed": seed,
                    "arm": arm,
                    "model": digest(path.read_bytes()),
                    "table": t.id,
                    "seconds": seconds,
                    "metrics": score,
                    "delta": score["independent"] - base["independent"],
                    "proof": proof.model_dump(),
                    "new": greedy(t, target.sample),
                    "dependence": dependence(d, pred, mutable(d)),
                    "guard": case.passes(pred),
                    "kept": sum(r.holds(d, pred) for r in case.rules),
                    "rules": len(case.rules),
                    "losses": int((pred[case.anchors] != case.old[case.anchors]).sum()),
                    "fraction": trace["fraction"],
                    "distance": distance,
                    "corrected_pool": int(
                        (
                            pred[case.pools["multi"]] != case.old[case.pools["multi"]]
                        ).sum()
                    ),
                    **counts,
                }
                if arm == "hard" and not r["guard"]:
                    raise RuntimeError("hard guard")
                rows.append(r)
                atomic(out / f"{arm}.json", {"row": r, "trace": trace})
            atomic(
                out / "done.json",
                {
                    "seed": seed,
                    "environment": environment(),
                    "commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], text=True
                    ).strip(),
                    "rows": rows,
                },
            )
            print(seed, len(rows), diagnostic["cosine"], solver["status"], flush=True)


if __name__ == "__main__":
    main()
