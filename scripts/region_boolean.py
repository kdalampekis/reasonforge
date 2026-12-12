import json
import time
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case

from reasonforge.core import digest, environment
from reasonforge.counterexamples import oracle
from reasonforge.experiment import metrics
from reasonforge.memory import atomic, lock
from reasonforge.p3.changes import Cubes, explain_changes, partition
from reasonforge.regions.repair import conflict, construct, train
from reasonforge.solver import exact
from reasonforge.training import checkpoint, quantize


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/boolean_v3")
    with lock(root):
        for item in json.loads(Path("results/next/balanced.json").read_text()):
            seed = item["seed"]
            ids = item["balanced"]["required"]
            c = load_case(seed)
            out = root / str(seed)
            if (out / "done.json").exists():
                continue
            out.mkdir(exist_ok=True)
            d = c.d
            assert all(oracle(d.X[i]) == d.y[i] for i in c.flips)
            assert np.all(c.target.mask(d)[c.pools["single"]])
            old = Cubes(c.old)
            idx = np.load(f"artifacts/pilot_v1/D0_planted_{seed}/splits.npz")
            sets = {k: idx[k] for k in ("independent", "iid", "reverse")}
            baseline = metrics(d, c.old, sets, c.old)
            rows = []
            for arm in [
                "teacher",
                "staged",
                "project",
                "rank2",
                "target",
                "null",
                "hard",
                "contrast",
                "relation",
                "cegis",
                "hybrid",
                "mask",
                "refit",
                "formula",
                "skip",
            ]:
                tick = time.perf_counter()
                if arm in ("mask", "refit", "formula", "skip"):
                    net = construct(c, arm, ids)
                    trace = {}
                else:
                    net, trace = train(c, arm, ids)
                elapsed = time.perf_counter() - tick
                path = out / f"{arm}.pt"
                checkpoint(net, path)
                layers = quantize(net)
                p = exact(d.X, layers).argmax(1)
                pairs, counts = explain_changes(old, p, d.y)
                np.savez_compressed(
                    out / f"{arm}.npz",
                    pred=p,
                    category=partition(c.old, p, d.y),
                    reasons=pairs,
                )
                cost = sum(
                    int(
                        np.abs(
                            b
                            - np.pad(a, [(0, j - i) for i, j in zip(a.shape, b.shape)])
                        ).sum()
                    )
                    for orig, new in zip(quantize(c.parent), layers)
                    for a, b in zip(orig, new)
                )
                score = metrics(d, p, sets, c.old)
                lost = int((c.old[c.anchors] != p[c.anchors]).sum())
                inv = int((np.ptp(p[c.g], axis=1) > 0).sum())
                satisfied = bool(np.array_equal(p[ids], d.y[ids]) and inv == 0)
                kept = sum(r.holds(d, p) for r in c.rules)
                forbidden = not c.target.holds(d, p)
                utility = float((p[c.train] == d.y[c.train]).mean())
                strict = (
                    satisfied
                    and forbidden
                    and lost == 0
                    and kept == len(c.rules)
                    and utility >= 0.9
                )
                if arm in ("formula", "skip"):
                    assert strict and counts["corrupted"] == counts["retained"] == 0
                if arm in ("hard", "hybrid"):
                    assert c.passes(p)
                rows.append(
                    dict(
                        method=arm,
                        seconds=elapsed,
                        sha=digest(path.read_bytes()),
                        before=old.reason(c.target.sample),
                        after=Cubes(p).reason(c.target.sample),
                        metrics=score,
                        delta=score["independent"] - baseline["independent"],
                        drift=float((c.old != p).mean()),
                        lost=lost,
                        inconsistent=inv,
                        balanced=satisfied,
                        kept=kept,
                        rules=len(c.rules),
                        forbidden_removed=forbidden,
                        train_utility=utility,
                        strict=strict,
                        l1=cost,
                        budgets=[
                            k
                            for k in (1024, 4096, 8192, 65536)
                            if cost <= k and satisfied
                        ],
                        **counts,
                    )
                )
                atomic(out / f"{arm}.json", trace)
            atomic(
                out / "done.json",
                {
                    "seed": seed,
                    "environment": environment(),
                    "baseline": baseline,
                    "conflict": conflict(c),
                    "rows": rows,
                },
            )
            print(
                seed,
                [(r["method"], r["l1"], r["balanced"]) for r in rows[-4:]],
                flush=True,
            )


if __name__ == "__main__":
    main()
