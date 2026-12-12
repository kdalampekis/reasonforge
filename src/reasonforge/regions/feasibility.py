from fractions import Fraction

import numpy as np
import z3
from scipy.optimize import linprog


def validate_hull(h: np.ndarray, required: dict[int, int], certificate: dict) -> bool:
    # Convex hull intersection rules out even an unbounded affine separator.
    rows = certificate["rows"]
    weights = list(map(Fraction, certificate["weights"]))
    if (
        h.ndim != 2
        or h.dtype.kind not in "iu"
        or len(rows) != len(weights)
        or not rows
        or min(weights) <= 0
        or any(
            j not in required or j < 0 or j >= len(h) or required[j] not in (0, 1)
            for j in rows
        )
    ):
        return False
    signed = [w * (1 - 2 * int(required[j])) for w, j in zip(weights, rows)]
    return sum(signed) == 0 and all(
        sum(int(x) * w for x, w in zip(col, signed)) == 0 for col in h[rows].T
    )


def intersection(h: np.ndarray, required: dict[int, int]) -> dict | None:
    ids = np.asarray(list(required))
    signs = 1 - 2 * np.asarray(list(required.values()))
    a = np.column_stack((h[ids], np.ones(len(ids), dtype=int))) * signs[:, None]
    A = np.vstack((a.T, np.ones(len(ids))))
    lp = linprog(
        np.zeros(len(ids)),
        A_eq=A / np.maximum(1, np.abs(A).max(1, keepdims=True)),
        b_eq=np.r_[np.zeros(a.shape[1]), 1],
    )
    if not lp.success:
        return None
    nz = np.flatnonzero(lp.x > 1e-10)
    s = z3.SolverFor("QF_LRA")
    s.set(timeout=3000)
    v = [z3.Real(f"v{i}") for i in nz]
    s.add(*[x >= 0 for x in v], z3.Sum(v) == 1)
    for col in a[nz].T:
        s.add(z3.Sum([int(k) * x for k, x in zip(col, v)]) == 0)
    if s.check() != z3.sat:
        return None
    terms = [
        (int(j), s.model()[x].as_fraction())
        for j, x in zip(ids[nz], v)
        if s.model()[x].as_fraction() > 0
    ]
    proof = {"rows": [j for j, _ in terms], "weights": [str(w) for _, w in terms]}
    if not validate_hull(h, required, proof):
        raise ValueError("certificate mismatch")
    return proof


def propagate(
    h: np.ndarray, required: dict[int, int], groups: np.ndarray
) -> list[dict]:
    current = required.copy()
    events = []
    proof = intersection(h, current)
    if proof:
        return [{"proof": proof}]
    for i, g in enumerate(groups):
        if int(g[0]) in current:
            continue
        for label in (0, 1):
            proof = intersection(h, current | dict.fromkeys(g.tolist(), label))
            if proof:
                events.append({"group": i, "excluded": label, "proof": proof})
                current.update(dict.fromkeys(g.tolist(), 1 - label))
                proof = intersection(h, current)
                if proof:
                    return events + [{"proof": proof}]
                break
    return events


def replay(
    h: np.ndarray, required: dict[int, int], groups: np.ndarray, events: list[dict]
) -> str:
    current = required.copy()
    for k, event in enumerate(events):
        if "group" not in event:
            if k != len(events) - 1 or not validate_hull(h, current, event["proof"]):
                raise ValueError("terminal proof")
            return "INFEASIBLE"
        g = groups[event["group"]].tolist()
        y = event["excluded"]
        if (
            y not in (0, 1)
            or set(current).intersection(g)
            or not validate_hull(h, current | dict.fromkeys(g, y), event["proof"])
        ):
            raise ValueError("invalid inference")
        current.update(dict.fromkeys(g, 1 - y))
    return "UNKNOWN"


def options(status: str) -> list[str]:
    if status == "INFEASIBLE":
        return ["alter representation", "review conflicting anchor fibers"]
    if status == "UNKNOWN":
        return ["retain unresolved", "branch on unconstrained fibers"]
    raise ValueError("unknown evidence")
