import time
from collections.abc import Callable
from typing import Any

import numpy as np
import z3

from .core import Result, digest

Layers = list[tuple[np.ndarray, np.ndarray]]
SCALE = 256


def exact(X: np.ndarray, layers: Layers) -> np.ndarray:
    a = X.astype(np.int64)
    bound = 1
    for k, (w, b) in enumerate(layers):
        if (
            w.dtype != np.int64
            or b.dtype != np.int64
            or w.shape != (len(b), a.shape[1])
        ):
            raise ValueError("integer layer")
        scale = SCALE**k
        bound = bound * w.shape[1] * max(
            abs(int(w.min())), abs(int(w.max()))
        ) + scale * max(abs(int(b.min())), abs(int(b.max())))
        if bound >= 2**63 or scale >= 2**63:
            raise OverflowError
        a = a @ w.T + b * scale
        if k + 1 < len(layers):
            a = np.maximum(a, 0)
    return a


def encode(v: list, layers: Layers) -> Any:
    a = v
    for k, (w, b) in enumerate(layers):
        a = [
            z3.Sum([int(q) * xi for q, xi in zip(row, a)]) + int(bi) * SCALE**k
            for row, bi in zip(w, b)
        ]
        if k + 1 < len(layers):
            a = [z3.If(z >= 0, z, 0) for z in a]
    if len(a) != 2:
        raise ValueError("binary logits only")
    return a[1] > a[0]


def tree(v: list, node: Any) -> Any:
    if isinstance(node, int):
        return z3.BoolVal(bool(node))
    i, left, right = node
    return z3.If(v[i] == 0, tree(v, left), tree(v, right))


def query(
    x: np.ndarray,
    S: tuple[int, ...],
    c: int,
    build: Callable,
    replay: Callable,
    ms: int = 1000,
) -> Result:
    start = time.perf_counter()
    v = [z3.Int(f"x{i}") for i in range(len(x))]
    if (
        not np.isin(x, [0, 1]).all()
        or any(i < 0 or i >= len(x) for i in S)
        or c not in (0, 1)
    ):
        raise ValueError("query")
    s = z3.Solver()
    s.add(*[z3.Or(b == 0, b == 1) for b in v])
    s.add(*[v[i] == int(x[i]) for i in S])
    s.add(build(v) != bool(c))
    q = digest([s.sexpr(), ms, "identity-first-v1"])

    def result(status: Any, detail: str = "", w: tuple | None = None) -> Result:
        return Result(
            status=status,
            query=q,
            backend=f"z3-{z3.get_version_string()}-{ms}ms",
            seconds=time.perf_counter() - start,
            witness=w,
            detail=detail,
        )

    if ms <= 0:
        return result("UNKNOWN", "budget")
    s.set(timeout=ms)
    r = s.check()
    if r == z3.unsat:
        return result("PROVED", "solver UNSAT")
    if r != z3.sat:
        return result("UNKNOWN", s.reason_unknown())
    m = s.model()
    z = np.array([m.eval(b).as_long() for b in v])
    if not np.isin(z, [0, 1]).all() or any(x[i] != z[i] for i in S) or replay(z) == c:
        return result("ERROR", "replay failed")
    return result("REFUTED", "replayed", tuple(z.tolist()))
