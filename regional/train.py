"""All updates are full batch. No held-out feature or score is needed."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as vec
from torch.nn.utils import vector_to_parameters as put

from iterative.signals import matrix, penalty
from iterative.train import bits, net, replay, update
from learning.pilot import check, shortcut, truth
from reasonforge.lab.geometry import remove_conflict
from regional.regions import decompose, extract, laws, rank, risk_plans
from transfer.engine import forward
from transfer.independent import lookup, truth2

ROOT = Path("artifacts/lr04")
SEEDS = range(9101, 9111)
LOOP = [
    "static",
    "fresh",
    "flat",
    "region",
    "continuous",
    "hard",
    "soft",
    "project",
    "replay",
    "budget",
    "combined",
]
BUDGETS = [5, 10, 25, 50, 100]


def target(seed, q):
    y = truth2(q) if seed < 9106 else truth(q)
    assert np.array_equal(
        y, lookup(q) if seed < 9106 else np.array([check(int(i)) for i in q])
    )
    return y


def problem(seed):
    q = (336 + 4 * (seed - 9101)) * 256 + np.arange(512)
    y = target(seed, q)
    s = shortcut(3, q)
    g = np.random.default_rng(seed)
    x = []
    for j in range(32):
        a = j // 16 * 256 + j % 16 + 16 * np.arange(16)
        x.append(g.choice(a[s[a] == (y[a[0]] ^ (g.random() >= 0.94))]))
    return q, np.array(x), y, laws(q, y, s)


def accept(model, X, old, good, y, cap):
    diff = vec(model.parameters()).detach() - old
    for trial, step in enumerate([1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0], 1):
        put(old + diff * step, model.parameters())
        if ((replay(model, X)[0] > 0) != y)[good].sum() <= cap:
            return step, trial
    raise ArithmeticError("lost feasible checkpoint")


def fit(seed, d):
    d.mkdir()
    torch.manual_seed(seed)
    q, x, y, env = problem(seed)
    m = net(17, 0)
    X = bits(q, 17)
    Y = torch.tensor(y, dtype=torch.double)
    log = {"initial": update(m, X, Y, x, x, 120, 0.01)}
    torch.save(m.state_dict(), d / "parent.pt")
    z0, _ = replay(m, X)
    masks = extract(x, z0)
    terms, owners, R, N = masks
    orders = rank(x, z0, masks, seed)
    p = z0 > 0
    good, bad, _ = decompose(R, p, y)
    protect = good.any(0)
    repair = bad.any(0)
    parts = matrix([np.flatnonzero(g) for g in bad if g.any()])
    wrong = p != y
    plans, est, risk = risk_plans(x, R, wrong, z0, env, seed)
    np.savez(
        d / "domain.npz",
        q=q,
        x=x,
        y=y,
        terms=terms,
        owners=owners,
        complete_masks=R,
        contrast_masks=N,
        env=env,
        estimate=est,
        risk=risk,
        **orders,
    )

    def reset():
        m.load_state_dict(torch.load(d / "parent.pt", weights_only=True))

    def save(key, loss, c, start, step=1.0, checks=0, activated=0):
        pred = replay(m, X)[0]
        extract(x, pred)
        torch.save(m.state_dict(), d / f"{key}.pt")
        log[key] = {
            "loss": loss,
            "rows": c.tolist(),
            "cpu": time.process_time() - start,
            "step": step,
            "checks": checks,
            "activated": activated,
        }

    for policy, order in orders.items():
        for n in BUDGETS:
            reset()
            start = time.process_time()
            c = order[:n]
            assert len(np.unique(np.r_[x, c])) == 32 + n
            obs = np.full(len(y), -1)
            obs[x] = y[x]
            obs[c] = y[c]
            losses = update(
                m, X, torch.tensor(obs, dtype=torch.double), x, c, 30, 0.003
            )
            save(policy + str(n), losses, c, start)

    # Independent truth may now supervise the entire training domain.
    def sample(b, r):
        perm = np.random.default_rng([seed, r]).permutation(len(y))
        return perm[np.argsort(~b[perm], kind="stable")][:32]

    for arm in LOOP:
        reset()
        opt = torch.optim.Adam(m.parameters(), lr=0.003)
        seen = np.zeros(len(y), bool)
        for r in range(10):
            start = time.process_time()
            now = (replay(m, X)[0] > 0) != y
            prev = seen & ~now
            seen |= now
            if arm != "continuous":
                opt = torch.optim.Adam(m.parameters(), lr=0.003)
            old = vec(m.parameters()).detach().clone()
            c = (
                sample(wrong, 0)
                if arm == "static"
                else sample(now, r)
                if arm == "fresh"
                else np.flatnonzero(repair)
            )
            losses = []
            active = 0
            for _ in range(12):
                opt.zero_grad()
                v = m(X).flatten()
                b = torch.nn.functional.binary_cross_entropy_with_logits(
                    v, Y, reduction="none"
                )
                corr = (
                    b[c].mean()
                    if arm in ("static", "fresh", "flat") and len(c)
                    else penalty("maximum", parts, v, Y, b)
                )
                loss = (b[x].mean() + corr) / 2
                if arm in ("soft", "combined") and protect.any():
                    loss = (
                        loss
                        + 0.2 * (1 - (2 * Y[protect] - 1) * v[protect]).relu().mean()
                    )
                if arm in ("replay", "combined") and prev.any():
                    loss = loss + 0.5 * b[prev].mean()
                projection = arm in ("project", "combined") and protect.any()
                if projection:
                    grad = vec(
                        torch.autograd.grad(
                            b[protect].mean(), list(m.parameters()), retain_graph=True
                        )
                    )
                    before = vec(m.parameters()).detach()
                loss.backward()
                opt.step()
                if projection:
                    with torch.no_grad():
                        change = vec(m.parameters()) - before
                        active += int((grad @ change) > 0)
                        put(before + remove_conflict(change, grad), m.parameters())
                losses.append(loss.item())
            step, checks = 1.0, 0
            if arm in ("hard", "budget", "combined"):
                step, checks = accept(
                    m,
                    X,
                    old,
                    protect,
                    y,
                    0 if arm == "hard" else int(protect.sum() * 0.02),
                )
            save(arm + str(r + 1), losses, c, start, step, checks, active)
    # Secondary one-round diagnostics.
    u = x[:, None] ^ (np.arange(16) * 16)
    opp = np.array([x[np.flatnonzero(y[x] != y[i])[0]] for i in x])
    assert (y[u] == y[x, None]).all() and (y[opp] != y[x]).all()
    boundary = (N & wrong[None, :]) & ((np.arange(len(y)) ^ x[:, None]) & 15 == 0)
    boundary_rows = np.flatnonzero(boundary.any(0))
    bidx = sample(wrong, 0)
    for k in [
        *plans,
        "points",
        "boundary",
        "roles",
        "pair",
        "invariance",
        "conditional",
        "contrastive",
        "higher",
        "oracle",
    ]:
        reset()
        start = time.process_time()
        opt = torch.optim.Adam(m.parameters(), lr=0.003)
        c = (
            np.flatnonzero(bad[plans[k]].any(0))
            if k in plans
            else boundary_rows
            if k in ("boundary", "roles")
            else np.arange(len(y))
            if k == "oracle"
            else bidx
        )
        losses = []
        for _ in range(30):
            opt.zero_grad()
            v, h = forward(m, X)
            b = torch.nn.functional.binary_cross_entropy_with_logits(
                v, Y, reduction="none"
            )
            loss = (b[x].mean() + (b[c].mean() if len(c) else b[x].mean())) / 2
            if k == "roles":
                loss = loss + 0.2 * penalty("maximum", parts, v, Y, b)
                pure = terms[~(terms & wrong).any(1)]
                if len(pure):
                    loss = loss + 0.2 * b[pure.any(0)].mean()
            if k == "pair":
                loss = loss + 0.2 * (1 - (2 * Y[x] - 1) * (v[x] - v[opp])).relu().mean()
            if k == "invariance":
                loss = loss + 0.2 * v[u].sigmoid().var(1, unbiased=False).mean()
            if k == "conditional":
                loss = (
                    loss
                    + 0.2 * v[u[x % 2 == 1]].sigmoid().var(1, unbiased=False).mean()
                )
            if k == "higher":
                loss = (
                    loss
                    + 0.2
                    * (1 - (2 * Y[x] - 1) * (v[u].amin(1) - v[opp]))
                    .relu()[Y[x] == 1]
                    .mean()
                )
            if k == "contrastive":
                a = torch.nn.functional.normalize(h)
                loss = (
                    loss
                    + 0.1
                    * torch.nn.functional.softplus(
                        ((a[opp] - a[u[:, 1]]) * a[x]).sum(1) / 0.2
                    ).mean()
                )
            loss.backward()
            opt.step()
            losses.append(loss.item())
        save(k, losses, c, start)
    (d / "log.json").write_text(json.dumps(log, allow_nan=False))


if __name__ == "__main__":
    ROOT.mkdir()
    start = time.process_time()
    for seed in SEEDS:
        fit(seed, ROOT / str(seed))
        print(seed, time.process_time() - start, flush=True)
    (ROOT / "done").touch()
