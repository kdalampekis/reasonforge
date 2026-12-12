import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector as vec
from torch.nn.utils import vector_to_parameters as put

from ..core import bits
from ..data import World
from ..p3.domain import Reason, groups
from ..p3.learn import contrastive, influence
from ..solver import exact
from ..training import penalty, quantize


@dataclass
class Case:
    d: World
    parent: nn.Sequential
    train: np.ndarray
    seed: int
    target: Reason
    pools: dict[str, np.ndarray]

    def __post_init__(self) -> None:
        d = self.d
        if d.X.shape[1] != 12 or not np.all(d.split[self.train] == "train"):
            raise ValueError("D0 train only")
        self.X, self.Y = torch.Tensor(d.X), torch.tensor(d.y)
        self.old = exact(d.X, quantize(self.parent)).argmax(1)
        self.g = groups(d)
        tr = np.unique(self.train)
        self.anchors = tr[self.old[tr] == d.y[tr]]
        for ids in self.pools.values():
            if not np.all(d.split[ids] == "repair") or np.any(
                self.old[ids] == d.y[ids]
            ):
                raise ValueError("invalid repair labels")
        self.rules = legitimate(d, self.old, self.anchors)
        self.guard = np.unique(
            np.concatenate([np.flatnonzero(r.mask(d)) for r in self.rules])
        )
        self.rule_rows = np.intersect1d(self.guard, self.anchors)
        self.teacher = self.parent(self.X).detach()
        self.score, self.cond = influence(
            self.parent, self.X, self.Y, self.train, self.pools["multi"]
        )
        self.top = tr[np.argsort(-self.score[tr])[:32]]
        self.flips = np.flatnonzero(d.split == "repair")
        self.flips = self.flips[self.old[self.flips] != d.y[self.flips]]

    def passes(self, p: np.ndarray) -> bool:
        return all(
            np.array_equal(p[i], self.old[i]) for i in (self.guard, self.anchors)
        )


def legitimate(d: World, p: np.ndarray, train: np.ndarray) -> list[Reason]:
    """Contextual reasons over permitted coordinates. Check semantics by four-bit formula."""
    rows: list[Reason] = []
    seen = set()
    for j in train:
        src = int(d.source[j])
        if src in seen:
            continue
        seen.add(src)
        x = d.X[j]
        c = int(p[j])
        if not np.all(p[d.source == src] == c):
            continue
        fixed = list(range(8))
        for i in range(7, -1, -1):
            s = tuple(v for v in fixed if v != i)
            r = Reason(int(j), s, c)
            z = bits(4)
            for k in s:
                if k < 4:
                    z = z[z[:, k] == x[k]]
            if r.holds(d, p) and np.all(
                ((z[:, 0] & z[:, 1]) | (z[:, 2] & z[:, 3])) == c
            ):
                fixed.remove(i)
        if not any(
            r.fixed == tuple(fixed) and np.array_equal(x[fixed], d.X[r.sample, fixed])
            for r in rows
        ):
            rows.append(Reason(int(j), tuple(fixed), c))
        if len(rows) == 16:
            break
    if not rows:
        raise ValueError("no certified contextual anchor")
    return rows


def gradient(net: nn.Sequential, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return vec(
        torch.autograd.grad(F.cross_entropy(net(x), y), tuple(net.parameters()))
    ).detach()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float | None:
    norm = a.norm() * b.norm()
    return float(a @ b / norm) if norm > 0 else None


def remove_conflict(step: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return step - (step @ g).clamp_min(0) * g / (g @ g).clamp_min(1e-18)


def rank_limit(delta: torch.Tensor, rank: int) -> torch.Tensor:
    U, s, V = torch.linalg.svd(delta, full_matrices=False)
    return (U[:, :rank] * s[:rank]) @ V[:rank]


def diagnose(case: Case) -> dict:
    m = case.parent
    ids = case.pools["multi"]
    a = case.anchors
    repair = gradient(m, case.X[ids], case.Y[ids])
    keep = gradient(m, case.X[a], case.Y[a])
    layers = []
    offset = 0
    for module in (m[0], m[2], m[4]):
        n = sum(p.numel() for p in module.parameters())
        r, k = repair[offset : offset + n], keep[offset : offset + n]
        layers.append([cosine(r, k), float(r.norm()), float(k.norm())])
        offset += n
    groups_ = case.g[case.d.split[case.g[:, 0]] == "train"]
    neurons = []
    with torch.no_grad():
        for layer in (0, 2):
            h = m[: layer + 2](case.X)[groups_]
            score = h.var(1).mean(0)
            for i, value in enumerate(score.tolist()):
                candidate = copy.deepcopy(m)
                next_layer = candidate[layer + 2]
                assert isinstance(next_layer, nn.Linear)
                next_layer.weight[:, i] = 0
                p = exact(case.d.X, quantize(candidate)).argmax(1)
                neurons.append(
                    {
                        "layer": layer,
                        "unit": i,
                        "variance": value,
                        "changed": int((p != case.old).sum()),
                        "lost": int((p[a] != case.old[a]).sum()),
                        "corrected": int((p[ids] != case.old[ids]).sum()),
                        "invariant": bool((np.ptp(p[case.g], axis=1) == 0).all()),
                    }
                )
    return {
        "cosine": cosine(repair, keep),
        "layers": layers,
        "neurons": neurons,
        "condition": case.cond,
        "top": case.top.tolist(),
    }


def fit_case(case: Case, arm: str, steps: int = 60) -> tuple[nn.Sequential, dict]:
    net = copy.deepcopy(case.parent)
    X, Y = case.X, case.Y
    if arm in ("head", "partial", "early"):
        chosen = {"head": (4,), "partial": (2, 4), "early": (0,)}[arm]
        for i, m in enumerate(net):
            if i not in chosen:
                m.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.0001)
    theta = vec(case.parent.parameters()).detach()
    rng = np.random.default_rng(case.seed + 123)
    keep_rng = np.random.default_rng(case.seed + 456)
    ids = case.pools.get(arm, case.pools["multi"])
    if arm == "influence":
        ids = case.top
    if arm == "up_random":
        ids = keep_rng.choice(np.unique(case.train), 32, replace=False)
    trace = []
    if arm == "null":
        jac = []
        for i in case.anchors[:16]:
            z = net(X[i])
            jac.append(vec(torch.autograd.grad(z[1] - z[0], tuple(net.parameters()))))
        _, s, V = torch.linalg.svd(torch.stack(jac).double(), full_matrices=False)
        basis = V[s > s.max() * 1e-7].float()
    if arm == "targeted":
        sal = gradient(net, X[ids], Y[ids]).abs()
        mask = sal >= torch.quantile(sal, 0.9)
    lam = float(arm.split("_")[1]) if arm.startswith("keep_") else 0.0
    if arm.startswith("combo_"):
        _, l, d, w = arm.split("_")
        lam = float(l)
    for _ in range(steps):
        batch = rng.choice(case.train, 128)
        edit = rng.choice(ids, 32)
        if arm == "balanced":
            label = int(case.d.y[ids[0]])
            other = case.flips[case.d.y[case.flips] != label]
            if not len(other):
                raise ValueError("no complementary errors")
            edit[:16] = keep_rng.choice(other, 16)
        if arm != "continued":
            batch[:32] = edit
        anchors = keep_rng.choice(
            case.rule_rows if arm == "legitimate" else case.anchors, 32
        )
        x = X[batch].requires_grad_(arm.startswith("combo_"))
        y = Y[batch]
        ce = F.cross_entropy(net(x), y)
        extra = ce.new_zeros(())
        if lam:
            extra = extra + lam * F.mse_loss(net(X[anchors]), case.teacher[anchors])
        if arm == "distill":
            extra = extra + 4 * F.kl_div(
                (net(X[anchors]) / 2).log_softmax(1),
                (case.teacher[anchors] / 2).softmax(1),
                reduction="batchmean",
            )
        if arm in ("legitimate", "anchor_ce"):
            extra = extra + F.cross_entropy(net(X[anchors]), Y[anchors])
        if arm in ("representation", "contrast") or arm.startswith("combo_"):
            twin = case.g[case.d.source[edit], keep_rng.integers(16, size=32)]
            if arm == "representation":
                extra = extra + F.mse_loss(net[:-1](X[edit]), net[:-1](X[twin]))
            elif arm == "contrast":
                extra = extra + contrastive(
                    net[:-1](X[edit]), net[:-1](X[twin]), Y[edit]
                )
            else:
                extra = (
                    extra
                    + float(d) * F.mse_loss(net(X[edit]), net(X[twin]))
                    + 0.1 * penalty(net(x), x, y, case.target.fixed)
                    + float(w) * (vec(net.parameters()) - theta).square().sum()
                )
        if arm == "projected":
            g = gradient(net, X[anchors], Y[anchors])
        old = vec(net.parameters()).detach()
        opt.zero_grad()
        (ce + extra).backward()
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), float("inf"), error_if_nonfinite=True
        )
        opt.step()
        with torch.no_grad():
            step = vec(net.parameters()) - old
            if arm == "projected":
                put(old + remove_conflict(step, g), net.parameters())
            if arm == "null":
                put(old + step - basis.T @ (basis @ step), net.parameters())
            if arm == "targeted":
                put(old + step * mask, net.parameters())
            if arm.startswith("rank"):
                for par, orig in zip(net.parameters(), case.parent.parameters()):
                    par.copy_(
                        orig + rank_limit(par - orig, int(arm[-1]))
                        if par.ndim == 2
                        else orig
                    )
        trace.append([ce.item(), extra.item()])
    fraction = 1.0
    if arm == "hard":
        delta = vec(net.parameters()).detach() - theta
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0):
            put(theta + fraction * delta, net.parameters())
            if case.passes(exact(case.d.X, quantize(net)).argmax(1)):
                break
    return net, {"curve": trace, "fraction": fraction}
