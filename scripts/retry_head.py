"""Retry the historical bounded feasibility questions, never promote them to optima."""

import json
import time
from pathlib import Path

import numpy as np
import z3
from geometry_study import load_case

from reasonforge.core import digest
from reasonforge.memory import atomic
from reasonforge.solver import exact
from reasonforge.training import quantize


def retry(seed: int, labels: dict[int, int], pairs: list, cap: int, prior: str) -> dict:
    case = load_case(seed)
    w = quantize(case.parent)
    h = np.maximum(exact(case.d.X, w[:-1]), 0)
    logit = exact(case.d.X, w)
    solver = z3.SolverFor("QF_LIA")
    solver.set(timeout=15000)
    x = [z3.Int(f"x{i}") for i in range(h.shape[1] + 1)]
    magnitude = [z3.Int(f"m{i}") for i in range(len(x))]
    for m, v in zip(magnitude, x):
        solver.add(m >= v, m >= -v)
    solver.add(z3.Sum(magnitude) <= cap)

    def vote(i: int):
        return (
            int(logit[i, 1])
            - int(logit[i, 0])
            + z3.Sum([int(a) * v for a, v in zip([*h[i], 65536], x)])
            > 0
        )

    for k, c in labels.items():
        solver.add(vote(k) == bool(c))
    for u, v in pairs:
        solver.add(vote(u) == vote(v))
    key = digest(solver.sexpr())
    start = time.perf_counter()
    status = solver.check()
    result = {
        "seed": seed,
        "cap": cap,
        "prior": prior,
        "seconds": time.perf_counter() - start,
        "query": key,
        "status": str(status),
        "pairs": len(pairs),
    }
    if status == z3.sat:
        step = [solver.model().eval(v).as_long() for v in x]
        w[-1][0][1] += step[:-1]
        w[-1][1][1] += step[-1]
        p = exact(case.d.X, w).argmax(1)
        if (
            sum(map(abs, step)) > cap
            or any(p[k] != c for k, c in labels.items())
            or any(p[u] != p[v] for u, v in pairs)
        ):
            raise RuntimeError("constraint replay")
        result.update(step=step, remaining=int((np.ptp(p[case.g], axis=1) > 0).sum()))
    return result


def main() -> None:
    out = []
    last = json.loads(Path("results/head/D0_planted_37.json").read_text())
    for seed, r in [(37, last)] + [
        (a["seed"], a["trace"][-1])
        for a in json.loads(Path("results/p3/cegis.json").read_text())
    ]:
        if r["status"] == "UNKNOWN":
            cap, _, prior = r["trace"][-1]
            out.append(
                retry(seed, {int(k): v for k, v in r["labels"].items()}, [], cap, prior)
            )
            print(out[-1], flush=True)
    for p in sorted(Path("artifacts/geometry_v2").glob("*/analysis.json")):
        s = json.loads(p.read_text())["solver"]
        seed = int(p.parent.name)
        if s["status"] == "UNKNOWN":
            case = load_case(seed)
            pairs = [pair for r in s["rounds"] for pair in r.get("pairs", [])]
            out.append(
                retry(
                    seed,
                    {k: int(case.d.y[k]) for k in s["required"]},
                    pairs,
                    4096,
                    s["rounds"][-1]["query"],
                )
            )
            print(out[-1], flush=True)
    atomic(Path("results/next/head_retries.json"), out)


if __name__ == "__main__":
    main()
