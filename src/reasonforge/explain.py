from itertools import combinations

import numpy as np
import z3

from .core import Table


def greedy(t: Table, j: int, order: list[int] | None = None) -> tuple[int, ...]:
    x, c = t.X[j], int(t.y[j])
    S = list(range(len(x)))
    for i in order if order is not None else S.copy():
        if t.check(x, tuple(k for k in S if k != i), c).status == "PROVED":
            S.remove(i)
    certify(t, j, tuple(S))
    return tuple(S)


def certify(t: Table, j: int, S: tuple[int, ...]) -> None:
    x, c = t.X[j], int(t.y[j])
    if t.check(x, S, c).status != "PROVED" or any(
        t.check(x, S[:i] + S[i + 1 :], c).status != "REFUTED" for i in range(len(S))
    ):
        raise ValueError("uncertified reason")


def minimum(t: Table, j: int, limit: int = 100) -> tuple[int, ...] | None:
    x, c = t.X[j], int(t.y[j])
    v = [z3.Bool(f"s{i}") for i in range(len(x))]
    opt = z3.Optimize()
    opt.set(timeout=1000)
    objective = opt.minimize(z3.Sum([z3.If(b, 1, 0) for b in v]))
    for _ in range(limit):
        if opt.check() != z3.sat or str(objective.lower()) != str(objective.upper()):
            return None
        S = tuple(i for i, b in enumerate(v) if z3.is_true(opt.model().eval(b)))
        r = t.check(x, S, c)
        if r.status == "PROVED":
            certify(t, j, S)
            return S
        if r.witness is None:
            return None
        opt.add(z3.Or([v[i] for i in np.flatnonzero(x != r.witness)]))
    return None


def subsets(n: int):
    for k in range(n + 1):
        yield from combinations(range(n), k)


def families(t: Table, j: int, cap: int = 4096) -> dict:
    x = t.X[j]
    diffs = sorted(
        {tuple(np.flatnonzero(z != x).tolist()) for z in t.X[t.y != t.y[j]]},
        key=lambda a: (len(a), a),
    )
    contrasts: list[tuple[int, ...]] = []
    for d in diffs:
        if not any(set(s) <= set(d) for s in contrasts):
            contrasts.append(d)
    reasons: list[tuple[int, ...]] = []
    complete = True
    active = sorted({i for d in contrasts for i in d})
    for step, idx in enumerate(subsets(len(active))):
        if step >= cap:
            complete = False
            break
        S = tuple(active[i] for i in idx)
        if not any(set(s) <= set(S) for s in reasons) and all(
            set(S).intersection(d) for d in contrasts
        ):
            certify(t, j, S)
            reasons.append(S)
    return {
        "contrastive": contrasts,
        "robustness": len(contrasts[0]) if contrasts else None,
        "minimal": reasons,
        "complete": complete,
    }


def independence(t: Table, A: tuple[int, ...]) -> dict:
    if not set(A) <= set(range(t.X.shape[1])):
        raise ValueError("protected indices")
    seen: dict[bytes, int] = {}
    for j, row in enumerate(np.delete(t.X, A, axis=1)):
        i = seen.setdefault(row.tobytes(), j)
        if t.y[i] != t.y[j]:
            return {"status": "REFUTED", "pair": [i, j]}
    return {"status": "PROVED", "pair": None}


def synthesize(
    t: Table, rules: list[tuple[str, dict[int, int], int, bool]], labels: dict[int, int]
) -> dict:
    """Exact finite hard feasibility followed by minimum output drift."""
    F = [z3.Bool(f"f{i}") for i in range(len(t.X))]
    solver = z3.Solver()
    solver.set(timeout=3000)
    clauses = []
    ids = set()
    for name, lit, c, require in rules:
        if (
            name in ids
            or c not in (0, 1)
            or any(i < 0 or i >= len(t.X[0]) or v not in (0, 1) for i, v in lit.items())
        ):
            raise ValueError("rule")
        ids.add(name)
        match = [
            f == (c == 1)
            for f, x in zip(F, t.X)
            if all(x[i] == v for i, v in lit.items())
        ]
        if not match:
            raise ValueError("infeasible reason")
        clauses.append((name, z3.And(match) if require else z3.Not(z3.And(match))))
    for j, y in labels.items():
        if not 0 <= j < len(F) or y not in (0, 1):
            raise ValueError("label")
        clauses.append((f"label:{j}", F[j] == bool(y)))
    tracks = [z3.FreshBool() for _ in clauses]
    for b, (_, expr) in zip(tracks, clauses):
        solver.assert_and_track(expr, b)
    status = solver.check()
    if status == z3.unsat:
        return {
            "status": "CONFLICT",
            "core": [
                name
                for b, (name, _) in zip(tracks, clauses)
                if b in solver.unsat_core()
            ],
        }
    if status != z3.sat:
        return {"status": "UNKNOWN"}
    opt = z3.Optimize()
    opt.set(timeout=3000)
    for _, expr in clauses:
        opt.add(expr)
    for f, y in zip(F, t.y):
        opt.add_soft(f == bool(y))
    if opt.check() != z3.sat:
        return {"status": "UNKNOWN"}
    m = opt.model()
    return {"status": "OPTIMAL", "outputs": [int(z3.is_true(m.eval(f))) for f in F]}
