import copy

import numpy as np
import torch
from scipy.optimize import linprog
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector as vec
from torch.nn.utils import vector_to_parameters as put

from ..lab.geometry import Case, cosine, gradient, rank_limit, remove_conflict
from ..p3.learn import contrastive
from ..solver import exact
from ..training import quantize


def conflict(c: Case) -> list:
    a = gradient(c.parent, c.X[c.anchors], c.Y[c.anchors])
    b = gradient(c.parent, c.X[c.pools["multi"]], c.Y[c.pools["multi"]])
    layers = []
    offset = 0
    for name, p in c.parent.named_parameters():
        x, y = a[offset : offset + p.numel()], b[offset : offset + p.numel()]
        layers.append(
            {
                "name": name,
                "cosine": cosine(x, y),
                "opposed": int((x * y < 0).sum()),
                "shared": int((x * y != 0).sum()),
                "total": p.numel(),
            }
        )
        offset += p.numel()
    return layers


def construct(c: Case, arm: str, ids: list) -> torch.nn.Sequential:
    net = copy.deepcopy(c.parent)

    def layer(k: int) -> torch.nn.Linear:
        m = net[k]
        assert isinstance(m, torch.nn.Linear)
        return m

    with torch.no_grad():
        if arm == "skip":
            for k in (0, 2, 4):
                m = net[k]
                assert isinstance(m, torch.nn.Linear)
                new = torch.nn.Linear(
                    m.in_features + 2 * (k != 0), m.out_features + 2 * (k != 4)
                )
                new.weight.zero_()
                new.bias.zero_()
                new.weight[: m.out_features, : m.in_features].copy_(m.weight)
                new.bias[: m.out_features].copy_(m.bias)
                net[k] = new
        if arm in ("formula", "skip"):
            # Two AND gates followed by identity and strict positive output.
            for i in range(2) if arm == "formula" else [-2, -1]:
                layer(0).weight[i].zero_()
                layer(0).weight[i, 2 * (i % 2) : 2 * (i % 2) + 2] = 1 / 256
                layer(0).bias[i] = -1 / 256
                layer(2).weight[i].zero_()
                layer(2).weight[i, i] = 1 / 256
                layer(2).bias[i] = 0
            layer(4).weight[1].copy_(layer(4).weight[0])
            layer(4).weight[
                1, slice(0, 2) if arm == "formula" else slice(-2, None)
            ] += 1 / 256
            layer(4).bias[1].copy_(layer(4).bias[0])
        elif arm in ("mask", "refit"):
            layer(0).weight[:, 8:] = 0
            if arm == "refit":
                h = exact(c.d.X, quantize(net)[:-1]).clip(min=0) / 65536
                a = np.column_stack((h[ids], np.ones(len(ids)))) * (
                    1 - 2 * c.d.y[ids, None]
                )
                lp = linprog(
                    np.ones(18), A_ub=np.column_stack((a, -a)), b_ub=-np.ones(len(a))
                )
                if lp.success:
                    v = torch.Tensor(lp.x[:9] - lp.x[9:])
                    layer(4).weight[1].copy_(layer(4).weight[0] + v[:-1])
                    layer(4).bias[1].copy_(layer(4).bias[0] + v[-1])
        else:
            raise ValueError(arm)
    return net


def train(c: Case, arm: str, ids: list) -> tuple:
    net = copy.deepcopy(c.parent)
    rng = np.random.default_rng(c.seed + 123)
    aux = np.random.default_rng(c.seed + 456)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.0001)
    theta = vec(net.parameters()).detach()
    x, y = c.X, c.Y
    jac = torch.stack(
        [
            vec(torch.autograd.grad(z, tuple(net.parameters()), retain_graph=True))
            for i in ids[1:]
            for z in net(x[i]).unbind()
        ]
    )
    _, s, v = torch.linalg.svd(jac.double(), full_matrices=False)
    basis = v[s > s.max() * 1e-7].float()
    sal = gradient(net, x[c.pools["multi"]], y[c.pools["multi"]]).abs()
    mask = sal >= torch.quantile(sal, 0.9)
    trace = []
    for step in range(60):
        batch = rng.choice(c.train, 128)
        edits = rng.choice(c.pools["multi"], 32)
        anchors = aux.choice(c.anchors, 32)
        batch[:32] = edits
        loss = F.cross_entropy(net(x[batch]), y[batch]) + F.mse_loss(
            net(x[anchors]), c.teacher[anchors]
        )
        if arm in ("relation", "contrast", "cegis", "hybrid"):
            twins = c.g[c.d.source[edits]]
            if arm == "contrast":
                pair = twins[np.arange(32), aux.integers(16, size=32)]
                loss = loss + 0.1 * contrastive(
                    net[:-1](x[edits]), net[:-1](x[pair]), y[edits]
                )
            else:
                logits = net(x[twins])
                loss = loss + 0.1 * logits.var(1, unbiased=False).mean()
                if arm in ("cegis", "hybrid"):
                    # Universal per source, existential refutation of the old rule
                    ce = F.cross_entropy(
                        logits.transpose(1, 2),
                        y[edits, None].expand(-1, 16),
                        reduction="none",
                    )
                    region = c.pools["single"]
                    witness = F.cross_entropy(
                        net(x[region]), y[region], reduction="none"
                    )
                    loss = loss + 0.1 * (ce.max(1).values.mean() + witness.min())
                if arm == "hybrid":
                    loss = loss + F.mse_loss(
                        net(x[c.rule_rows]), c.teacher[c.rule_rows]
                    )
        old = vec(net.parameters()).detach()
        g = gradient(net, x[anchors], y[anchors])
        opt.zero_grad()
        loss.backward()
        if arm == "staged":
            for i in [0, 2] if step < 20 else [0] if step < 40 else []:
                for p in net[i].parameters():
                    p.grad = None
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), float("inf"), error_if_nonfinite=True
        )
        opt.step()
        with torch.no_grad():
            change = vec(net.parameters()) - old
            if arm == "target":
                put(old + change * mask, net.parameters())
            if arm == "project":
                put(old + remove_conflict(change, g), net.parameters())
            if arm == "null":
                put(old + change - basis.T @ (basis @ change), net.parameters())
            if arm == "rank2":
                for p, q in zip(net.parameters(), c.parent.parameters()):
                    p.copy_(q + rank_limit(p - q, 2) if p.ndim == 2 else q)
        trace.append(loss.item())
    fraction = 1.0
    if arm in ("hard", "hybrid"):
        delta = vec(net.parameters()).detach() - theta
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0):
            put(theta + fraction * delta, net.parameters())
            if c.passes(exact(c.d.X, quantize(net)).argmax(1)):
                break
    return net, {"loss": trace, "fraction": fraction, "rank": len(basis)}
