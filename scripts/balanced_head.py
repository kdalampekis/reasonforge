import json
import time
from pathlib import Path

import numpy as np
import z3
from geometry_study import load_case

from reasonforge.core import digest
from reasonforge.lab.constraints import head_cegis
from reasonforge.lab.geometry import Case
from reasonforge.memory import atomic
from reasonforge.solver import exact
from reasonforge.training import quantize


def necessary(case: Case, required: list[int]) -> dict:
    w = quantize(case.parent)
    h = np.maximum(exact(case.d.X, w[:-1]), 0)
    scores = exact(case.d.X, w)
    v = [z3.Real(f"d{i}") for i in range(9)]
    mag = [z3.Real(f"m{i}") for i in range(9)]
    s = z3.SolverFor("QF_LRA")
    s.set(timeout=10000)
    for a, b in zip(v, mag):
        s.add(a <= b, -a <= b)
    s.add(z3.Sum(mag) <= 4096)
    for i in required:
        constraints = []
        for j in case.g[case.d.source[i]]:
            margin = (
                int(scores[j, 1])
                - int(scores[j, 0])
                + z3.Sum([int(x) * a for a, x in zip(v, [*h[j], 65536])])
            )
            constraints.append(margin >= 1 if case.d.y[i] else margin <= 0)
        s.assert_and_track(z3.And(constraints), f"fiber_{i}")
    tick = time.perf_counter()
    r = s.check()
    return {
        "status": str(r),
        "query": digest(s.sexpr()),
        "seconds": time.perf_counter() - tick,
        "core": list(map(str, s.unsat_core())) if r == z3.unsat else [],
    }


def main() -> None:
    out = []
    for seed in (11, 23, 37, 53, 71):
        c = load_case(seed)
        old = json.loads(
            Path(f"artifacts/geometry_v2/{seed}/analysis.json").read_text()
        )["solver"]
        rng = np.random.default_rng(seed)
        c.anchors = np.concatenate(
            [
                rng.choice(c.anchors[c.d.y[c.anchors] == i], 8, replace=False)
                for i in (0, 1)
            ]
        )
        r = head_cegis(c)
        assert sorted(np.bincount(c.d.y[r["required"]])) == [8, 9]
        a = necessary(c, old["required"])
        b = necessary(c, r["required"])
        if r["status"] == "PROVED" and b["status"] == "unsat":
            raise RuntimeError("inconsistent")
        out.append(
            {"seed": seed, "balanced": r, "necessary_old": a, "necessary_balanced": b}
        )
        print(seed, r["status"], a, b, flush=True)
    atomic(Path("results/next/balanced.json"), out)


if __name__ == "__main__":
    main()
