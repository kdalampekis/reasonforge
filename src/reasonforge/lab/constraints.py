import copy
import time

import numpy as np
import z3

from ..core import digest
from ..solver import exact
from ..training import quantize
from .geometry import Case


def head_cegis(case: Case, rounds: int = 8, ms: int = 1500) -> dict:
    w = quantize(case.parent)
    h = np.maximum(exact(case.d.X, w[:-1]), 0)
    logits = exact(case.d.X, w)
    delta = [z3.Int(f"d{i}") for i in range(h.shape[1] + 1)]
    solver = z3.Solver()
    solver.set(timeout=ms)
    solver.add(z3.Sum([z3.Abs(v) for v in delta]) <= 4096)

    def positive(i: int):
        return (
            int(logits[i, 1])
            - int(logits[i, 0])
            + z3.Sum([int(k) * v for k, v in zip([*h[i], 65536], delta)])
            > 0
        )

    rows = [int(case.pools["single"][0]), *map(int, case.anchors[:16])]
    for i in rows:
        solver.assert_and_track(positive(i) == bool(case.d.y[i]), f"label_{i}")
    info: dict = {
        "required": rows,
        "rounds": [],
        "status": "UNKNOWN",
        "z3": z3.get_version_string(),
        "ms": ms,
    }
    for k in range(rounds):
        start = time.perf_counter()
        res = solver.check()
        trace = {
            "outcome": str(res),
            "query": digest(solver.sexpr()),
            "elapsed": time.perf_counter() - start,
        }
        info["rounds"].append(trace)
        if res == z3.unknown:
            return {**info, "detail": solver.reason_unknown()}
        if res == z3.unsat:
            return {
                **info,
                "status": "INFEASIBLE_WITHIN_CAP",
                "core": list(map(str, solver.unsat_core())),
            }
        step = [solver.model().eval(v).as_long() for v in delta]
        new = copy.deepcopy(w)
        new[-1][0][1] += step[:-1]
        new[-1][1][1] += step[-1]
        p = exact(case.d.X, new).argmax(1)
        if np.any(p[rows] != case.d.y[rows]):
            raise RuntimeError("invalid solver model")
        bad = case.g[np.ptp(p[case.g], axis=1) > 0]
        pairs = [[int(g[p[g].argmin()]), int(g[p[g].argmax()])] for g in bad[:16]]
        trace.update(step=step, violating=len(bad), pairs=pairs)
        if not len(bad):
            return {**info, "status": "PROVED"}
        for i, j in pairs:
            solver.assert_and_track(positive(i) == positive(j), f"pair_{k}_{i}_{j}")
    return {**info, "detail": "round limit"}


def incompatible(u: int, v: int, source: np.ndarray) -> list[str]:
    if u == v or source[u] != source[v]:
        raise ValueError("need distinct rows within a source")
    a, b = z3.Bools("a b")
    s = z3.Solver()
    for name, clause in [
        (f"negative_{u}", z3.Not(a)),
        (f"positive_{v}", b),
        ("invariant", a == b),
    ]:
        s.assert_and_track(clause, name)
    if s.check() != z3.unsat:
        raise RuntimeError
    return list(map(str, s.unsat_core()))
