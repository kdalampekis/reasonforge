"""Finite right-linear SDDs and normalized weighted decision circuits.

A node (i,low,high) represents (~X_i AND low) OR (X_i AND high).
Zero is false, one is true. Unsupported branches have zero parameter.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations

import numpy as np


def rational(value) -> Q:
    # Keep NumPy fixed-width scalars out of Fraction arithmetic.
    return Q(value.item() if isinstance(value, np.generic) else value)


@dataclass(frozen=True)
class SDD:
    n: int
    support: tuple[bool, ...]
    nodes: tuple[tuple[int, int, int], ...]
    root: int

    def accepts(self, j: int) -> bool:
        if not 0 <= j < 1 << self.n:
            raise ValueError("outside domain")
        node = self.root
        while node > 1:
            i, l, r = self.nodes[node - 2]
            node = r if j >> i & 1 else l
        return node == 1


def compile_sdd(support) -> SDD:
    x = np.asarray(support)
    n = len(x).bit_length() - 1
    if (
        x.ndim != 1
        or not 1 <= n <= 16
        or len(x) != 1 << n
        or not np.isin(x, [0, 1]).all()
    ):
        raise ValueError("binary truth table")
    nodes: dict[tuple[int, int, int], int] = {}

    def visit(i, j):
        if i == n:
            return int(x[j])
        a, b = visit(i + 1, j), visit(i + 1, j + (1 << i))
        if not a and not b:
            return 0
        return nodes.setdefault((i, a, b), len(nodes) + 2)

    root = visit(0, 0)
    return SDD(n, tuple(map(bool, x)), tuple(nodes), root)


def weighted_model_count(sdd: SDD, literals) -> Q:
    if len(literals) != sdd.n or any(
        len(pair) != 2 or min(pair) < 0 for pair in literals
    ):
        raise ValueError("literal weights")
    values = [Q(0), Q(1)]
    for i, l, r in sdd.nodes:
        a, b = map(rational, literals[i])
        values.append(a * values[l] + b * values[r])
    return values[sdd.root]


@dataclass(frozen=True)
class PSDD:
    support: SDD
    mass: tuple[Q, ...]
    nodes: tuple[tuple[int, int, int, Q], ...]
    root: int


def learn_psdd(sdd: SDD, counts, alpha=0) -> PSDD:
    if len(counts) != len(sdd.support) or alpha < 0:
        raise ValueError("shape or prior")
    raw = []
    for allowed, c in zip(sdd.support, counts):
        if c < 0 or (not allowed and c):
            raise ValueError("outside support")
        mass = rational(c) + rational(alpha) if allowed else Q(0)
        if allowed and mass <= 0:
            raise ValueError("smoothing required")
        raw.append(mass)
    total = sum(raw, Q(0))
    if total == 0:
        raise ValueError("empty support")
    nodes: dict[tuple[int, int, int, Q], int] = {}

    def visit(i, j):
        if i == sdd.n:
            return int(raw[j] > 0), raw[j]
        l, a = visit(i + 1, j)
        r, b = visit(i + 1, j + (1 << i))
        if not a + b:
            return 0, Q(0)
        return nodes.setdefault((i, l, r, b / (a + b)), len(nodes) + 2), a + b

    root, _ = visit(0, 0)
    return PSDD(sdd, tuple(v / total for v in raw), tuple(nodes), root)


@dataclass(frozen=True)
class ArithmeticCircuit:
    model: PSDD

    def evaluate(
        self, evidence: dict[int, int], maximum: bool = False
    ) -> tuple[Q, int]:
        if any(
            not isinstance(i, (int, np.integer))
            or not 0 <= i < self.model.support.n
            or v not in (0, 1)
            for i, v in evidence.items()
        ):
            raise ValueError("evidence")
        a = [(Q(0), 0), (Q(1), 0)]
        for i, l, r, p in self.model.nodes:
            low = (1 - p) * a[l][0] if evidence.get(i, 0) == 0 else Q(0)
            high = p * a[r][0] if evidence.get(i, 1) == 1 else Q(0)
            if maximum:
                a.append((low, a[l][1]) if low >= high else (high, a[r][1] | (1 << i)))
            else:
                a.append((low + high, 0))
        return a[self.model.root]


def compile_arithmetic_circuit(p: PSDD) -> ArithmeticCircuit:
    return ArithmeticCircuit(p)


def reason_coverage(p: PSDD, e: dict) -> Q:
    return compile_arithmetic_circuit(p).evaluate(e)[0]


def compute_marginals(p: PSDD, e: dict) -> list[Q]:
    prior = reason_coverage(p, e)
    if not prior:
        raise ValueError("zero probability evidence")
    return [
        Q(e[i]) if i in e else reason_coverage(p, {**e, i: 1}) / prior
        for i in range(p.support.n)
    ]


def compute_mpe(p: PSDD, e: dict) -> tuple[int, Q] | None:
    mass, j = compile_arithmetic_circuit(p).evaluate(e, True)
    return (j, mass) if mass else None


def restrict(p: PSDD, event) -> tuple[PSDD, Q] | None:
    if len(event) != len(p.mass):
        raise ValueError("event")
    weights = [v if b else Q(0) for v, b in zip(p.mass, event)]
    total = sum(weights, Q(0))
    if not total:
        return None
    return learn_psdd(compile_sdd([v > 0 for v in weights]), weights), total


def probabilistic_counterexample(p: PSDD, bad, e: dict) -> tuple[int, Q] | None:
    sub = restrict(p, bad)
    if not sub:
        return None
    result = compute_mpe(sub[0], e)
    if not result:
        return None
    j, m = result
    return j, m * sub[1]


def probabilistic_reason(p: PSDD, pred: np.ndarray, j: int, threshold: Q) -> dict:
    """Minimum cardinality SDP by enumeration. No monotonicity assumption."""
    if (
        not 0 <= j < len(p.mass)
        or not p.mass[j]
        or not 0 < threshold <= 1
        or len(pred) != len(p.mass)
    ):
        raise ValueError("query")
    rows = np.arange(len(pred))
    # Exact rescaling enables vectorized subset queries without rounding.
    import math

    den = math.lcm(*(x.denominator for x in p.mass))
    w = np.asarray(
        [int(x * den) for x in p.mass], dtype=np.int64 if den < 2**63 else object
    )
    for k in range(p.support.n + 1):
        for s in combinations(range(p.support.n), k):
            mask = sum(1 << i for i in s)
            subset = ((rows ^ j) & mask) == 0
            prob = Q(int(w[subset & (pred == pred[j])].sum()), int(w[subset].sum()))
            if prob >= threshold:
                return {"fixed": list(s), "probability": str(prob)}
    raise RuntimeError("full assignment must suffice")


def dependency_risk(p: PSDD, pred: np.ndarray, twin: np.ndarray) -> Q:
    if (
        len(pred) != len(p.mass)
        or twin.shape != pred.shape
        or twin.dtype.kind not in "iu"
        or np.any((twin < 0) | (twin >= len(pred)))
    ):
        raise ValueError("pairing")
    return sum((v for v, change in zip(p.mass, pred != pred[twin]) if change), Q(0))


def repair_psdd(p: PSDD, factors) -> PSDD:
    if len(factors) != len(p.mass) or min(factors) <= 0:
        raise ValueError("strictly positive factors")
    return learn_psdd(p.support, [w * rational(f) for w, f in zip(p.mass, factors)])


def bayes_network(tables: list[tuple[tuple[int, ...], list[Q]]]) -> PSDD:
    if not 1 <= len(tables) <= 16:
        raise ValueError("size")
    weights = []
    for j in range(1 << len(tables)):
        mass = Q(1)
        for i, (parents, params) in enumerate(tables):
            if (
                len(set(parents)) != len(parents)
                or any(not 0 <= k < i for k in parents)
                or len(params) != 1 << len(parents)
            ):
                raise ValueError("topological CPT")
            prob = rational(
                params[sum(((j >> k) & 1) << r for r, k in enumerate(parents))]
            )
            if not 0 <= prob <= 1:
                raise ValueError("probability")
            mass *= prob if j >> i & 1 else 1 - prob
        weights.append(mass)
    return learn_psdd(compile_sdd([v > 0 for v in weights]), weights)


def em_step(p: PSDD, observations: list[dict], alpha: Q = Q(1)) -> PSDD:
    counts = [Q(0)] * len(p.mass)
    for e in observations:
        total = reason_coverage(p, e)
        if not total:
            raise ValueError("impossible observation")
        for j, v in enumerate(p.mass):
            if all(j >> i & 1 == b for i, b in e.items()):
                counts[j] += v / total
    return learn_psdd(p.support, counts, alpha)
