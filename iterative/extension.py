"""Extension fits, separate post-fit evaluation."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as vec
from torch.nn.utils import vector_to_parameters as put

from iterative.signals import (
    CYCLES,
    GROUP,
    OPERATORS,
    POINT,
    STUDENT,
    evidence,
    matrix,
    penalty,
    pick,
    regroup,
)
from iterative.train import ROOT, bits, choose, domain, net, replay, update
from learning.pilot import shortcut
from reasonforge.lab.geometry import rank_limit, remove_conflict
from transfer.engine import forward


def labels(seed, q):
    v = q % 16
    count = np.bitwise_count(v & 7 if seed % 2 else v >> 1)
    y = (count >= 2).astype(int) if seed % 2 else count % 2
    one = [3, 5, 6, 7, 11, 13, 14, 15] if seed % 2 else [2, 3, 4, 5, 8, 9, 14, 15]
    assert np.array_equal(y, np.isin(v, one))
    return y.astype(int)


def inputs(seed):
    if seed < 8000:
        return domain(seed, 3)
    q = np.arange(1024) + (256 + 10 * (seed - 8101)) * 256
    y = labels(seed, q)
    g = np.random.default_rng(seed)
    x = []
    for k in range(64):
        j = k // 16 * 256 + k % 16 + 16 * np.arange(16)
        x.append(g.choice(j[shortcut(3, q[j]) == (y[j[0]] ^ (g.random() >= 0.94))]))
    return q, np.array(x), y


def restore(m, d, name):
    m.load_state_dict(torch.load(d / f"{name}.pt", weights_only=True))


def cell(d, seed, a):
    d.mkdir()
    q, x, y = inputs(seed)
    torch.manual_seed(seed)
    m = net(16 + int(seed >= 8000), a)
    X = bits(q, m[0].in_features)
    Y = torch.tensor(y, dtype=torch.double)
    logs = {}
    if seed < 8000:
        src = ROOT / f"{seed}-3-{a}"
        restore(m, src, "init")
        torch.save(m.state_dict(), d / "init.pt")
        restore(m, src, "parent")
    else:
        torch.save(m.state_dict(), d / "init.pt")
        logs["pretrain"] = update(m, X, Y, x, x, 120, 0.01)
    torch.save(m.state_dict(), d / "parent.pt")
    z, _ = replay(m, X)
    p = z > 0
    f, g = evidence(x, y, z)
    alt = regroup(g, y, seed)
    B = matrix(g)
    A = matrix(alt)
    orbits = matrix([i ^ (16 * np.arange(16)) for i in x])
    safe = np.unique(np.concatenate(g)) if g else np.array([], dtype=int)
    assert np.all(y[safe] == p[safe])
    teacher = torch.tensor(z[safe]).sigmoid()
    neg = np.array([np.flatnonzero(y[x] != y[i])[0] for i in x])
    plans = (
        POINT
        + ["direct", "orbit"]
        + [k + s for k in GROUP + OPERATORS for s in ("", "_control")]
        + STUDENT
    )
    if seed < 8000:
        plans += CYCLES
    vectors: dict = {}
    for name in plans:
        start = time.process_time()
        k = name.removesuffix("_control")
        control = name != k
        student = k in STUDENT
        restore(m, d, "init" if student else "parent")
        theta = vec(m.parameters()).detach()
        ref = [w.detach().clone() for w in m.parameters()]
        opt = torch.optim.Adam(m.parameters(), lr=0.01 if student else 0.003)
        prev = p
        seen = np.zeros(len(p), bool)
        for r in range(5 if k in CYCLES else 1):
            key = f"{name}{r + 1}" if k in CYCLES else name
            if r and k != "continuous":
                opt = torch.optim.Adam(m.parameters(), lr=0.003)
            current = replay(m, X)[0] > 0
            policy = k if k in POINT else "fresh"
            if k in OPERATORS and not control:
                policy = "necessary"
            if k in CYCLES:
                if k == "adaptive":
                    ff, _ = evidence(x, y, current.astype(float))
                    c = (
                        pick("adaptive", x, y, current, ff, seed, r, seen)
                        if (seen & (current != y) & (prev == y)).any()
                        else choose(x, y, current, ff, seed, r, "reason")
                    )
                else:
                    c = choose(
                        x, y, current if k == "frozen" else p, f, seed, r, "reason"
                    )
                seen |= current != y
                prev = current
            else:
                c = pick(policy, x, y, p, f, seed)
            if student:
                c = x
            losses = []
            batches = []
            active = 0
            for step in range(120 if student else 30):
                if k == "curriculum" and step % 15 == 0:
                    c = pick(k, x, y, p, f, seed, step // 15)
                if step == 0 or (k == "curriculum" and step == 15):
                    batches.append(c.tolist())
                opt.zero_grad()
                v, h = forward(m, X)
                b = torch.nn.functional.binary_cross_entropy_with_logits(
                    v, Y, reduction="none"
                )
                loss = (b[x].mean() + b[c].mean()) / 2
                if k in GROUP:
                    loss = loss + 0.2 * penalty(k, A if control else B, v, Y, b)
                if k in ("direct", "orbit"):
                    loss = loss + 0.2 * penalty(
                        "hinge" if k == "direct" else "maximum", orbits, v, Y, b
                    )
                if k == "hidden":
                    loss = loss + 0.1 * (h[c] - h[x]).square().mean()
                if k == "contrast":
                    u = torch.nn.functional.normalize(h)
                    loss = (
                        loss
                        + 0.1
                        * torch.nn.functional.softplus(
                            ((u[x[neg]] - u[c]) * u[x]).sum(1) / 0.2
                        ).mean()
                    )
                if k in ("property", "hybrid"):
                    loss = loss + 0.2 * penalty("hinge", B, v, Y, b)
                if k in ("kd", "hybrid") and len(safe):
                    loss = (
                        loss
                        + 0.2
                        * torch.nn.functional.binary_cross_entropy_with_logits(
                            v[safe], teacher
                        )
                    )
                if k in ("project", "null"):
                    grad = vec(
                        torch.autograd.grad(
                            b[x].mean(), list(m.parameters()), retain_graph=True
                        )
                    )
                    before = vec(m.parameters()).detach()
                loss.backward()
                assert torch.isfinite(loss)
                losses.append(loss.item())
                if step == 0:
                    vectors[key + "G"] = vec([w.grad for w in m.parameters()]).numpy()
                if k == "head":
                    for w in m[:-1].parameters():
                        w.grad = None
                opt.step()
                with torch.no_grad():
                    if k in ("project", "null"):
                        delta = vec(m.parameters()) - before
                        active += int((delta @ grad) > 0)
                        change = (
                            remove_conflict(delta, grad)
                            if k == "project"
                            else delta
                            - (delta @ grad) * grad / (grad @ grad).clamp_min(1e-18)
                        )
                        put(before + change, m.parameters())
                    if k == "rank":
                        for w, u0 in zip(m.parameters(), ref, strict=True):
                            w.copy_(u0 + rank_limit(w - u0, 2) if w.ndim == 2 else u0)
            vectors[key + "U"] = (vec(m.parameters()).detach() - theta).numpy()
            torch.save(m.state_dict(), d / f"{key}.pt")
            post = replay(m, X)[0]
            ff, _ = evidence(x, y, post)
            logs[key] = {
                "loss": losses,
                "batches": batches,
                "active": active,
                "errors": int((current[c] != y[c]).sum()),
                "terms": sum(len(s) for s, _ in ff),
                "cpu": time.process_time() - start,
            }
    np.savez(d / "vectors.npz", **vectors)
    (d / "logs.json").write_text(json.dumps(logs))


def seeds(panel):
    start = {"dev": 6117, "new": 8101}[panel]
    return range(start, start + 8)


def root(panel):
    return Path("artifacts/lr03_" + panel)


if __name__ == "__main__":
    panel = sys.argv[1]
    d = root(panel)
    d.mkdir()
    start = time.process_time()
    for seed in seeds(panel):
        for arch in range(2):
            cell(d / f"{seed}-{arch}", seed, arch)
        print(seed, time.process_time() - start, flush=True)
    (d / "done").touch()
