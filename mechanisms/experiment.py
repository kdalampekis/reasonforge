import time

import numpy as np
import torch
from torch import nn

from mechanisms.design import (
    ARMS,
    COUNTS,
    ROOT,
    I,
    J,
    covers,
    make,
    primes,
    relations,
    save,
)
from reuse.core import codes, forward


def net(seed):
    torch.manual_seed(seed)
    m = nn.Module()
    m.layers = nn.ModuleList(
        [nn.Linear(i, j, dtype=torch.double) for i, j in [(16, 12), (12, 12), (12, 1)]]
    )
    return m


def fit(seed, X, tr, labels, masks, arm, path):
    m = net(seed)
    u = np.r_[tr, tr ^ 256]
    x = X[u]
    opt = torch.optim.Adam(m.parameters(), lr=0.03)
    Y = torch.tensor(np.tile(labels, 2), dtype=torch.double)
    losses = []
    layers = []
    method, _, schedule = arm.partition("_")
    for t in range(60):
        paired = {
            "": t % 6 == 0,
            "periodic": t % 6 == 0,
            "early": t < 10,
            "middle": 25 <= t < 35,
            "late": t >= 50,
        }[schedule] and method != "ordinary"
        n = len(tr) * (1 + paired)
        opt.zero_grad()
        h, s, z = forward(m, x[:n])
        loss = nn.functional.binary_cross_entropy_with_logits(z, Y[:n])
        if paired and method != "aug":
            c = []
            for a in codes(h):
                c.append(
                    np.minimum(
                        *[
                            np.bincount(a[np.tile(labels, 2) == i], minlength=4096)
                            for i in range(2)
                        ]
                    ).sum()
                )
            j = int(c[1] - c[0] >= c[0])
            layers.append(j)
            b = s[j]
            if method != "inv":
                dist = torch.cdist(b, b, compute_mode="donot_use_mm_for_euclid_dist")
                loss = loss + 0.25 * (1 - dist[masks[method]]).relu().square().mean()
            if method != "sep":
                loss = loss + 0.25 * (b[: len(tr)] - b[len(tr) :]).square().mean()
        assert torch.isfinite(loss)
        losses.append(float(loss.detach()))
        loss.backward()
        opt.step()
        if t in [29, 59]:
            torch.save(m.state_dict(), path / f"{arm}{t + 1}.pt")
    return losses, layers


def measure(key, path, X, y, v, h, tr):
    arm = key["arm"]
    m = net(key["seed"])
    pred = []
    with torch.no_grad():
        for t in [30, 60]:
            m.load_state_dict(torch.load(path / f"{arm}{t}.pt", weights_only=True))
            pred.append((forward(m, X)[2].numpy() > 0).astype(int))
    old, p = pred
    P = primes(p)
    coverage = covers(P, I)
    assert (coverage.any(1)).all() and not ((P[:, 2] != p[:, None]) & coverage).any()
    invalid = (coverage & (P[:, 2] != y[:, None])).any(0)
    np.savez_compressed(path / f"{arm}.npz", pred=pred, primes=P, invalid=invalid)

    def score(z):
        return 0.9 * (z[J + 256 * (1 - y[J])] == y[J]) + 0.1 * (
            z[J + 256 * y[J]] == y[J]
        )

    def mean(z):
        return np.mean([z[v[y[v] == i]].mean() for i in range(2)])

    errors = {}
    for name, w in [("mild", 0.6), ("medium", 0.75), ("strong", 0.9)]:
        bad = w * (p[J + 256 * (1 - y[J])] != y[J]) + (1 - w) * (
            p[J + 256 * y[J]] != y[J]
        )
        errors[name] = mean(bad)
    n = h.sum(1)
    common = v[n[v] > 1]
    rows = []
    for i, hit in enumerate(h.T):
        alone = v[hit[v] & (n[v] == 1)]
        assert len(alone)
        rows.append(
            dict(
                **key,
                term=i,
                n=len(alone),
                examples=(hit[tr % 256] & (n[tr % 256] == 1)).sum(),
                exclusive=score(p)[alone].mean(),
                inclusive=score(p)[v[hit[v]]].mean(),
                before=score(old)[alone].mean(),
            )
        )
    exclusive = np.array([r["exclusive"] for r in rows])
    before = np.array([r["before"] for r in rows])
    return dict(
        **key,
        **errors,
        natural=bad[v].mean(),
        worst=exclusive.min(),
        macro=exclusive.mean(),
        covered=(exclusive >= 0.8).mean(),
        shared=score(p)[common].mean() if len(common) else "",
        sharedN=len(common),
        retained=((before >= 0.8) & (exclusive >= 0.8)).sum(),
        eligible=(before >= 0.8).sum(),
        flips=(p[v] != p[v ^ 256]).mean(),
        positive=P[:, 2].sum(),
        negative=(1 - P[:, 2]).sum(),
        false=invalid.sum(),
        falseRate=invalid.mean(),
    ), rows


def run(timing=False):
    prefix = "timing_" if timing else ""
    arms = (
        [
            a + "_" + b
            for a in ["inv", "combined", "aug"]
            for b in ["early", "middle", "late", "periodic"]
        ]
        if timing
        else ARMS
    )
    if not timing:
        ROOT.mkdir()
    main = []
    details = []
    design = []
    for count in COUNTS[2:] if timing else COUNTS:
        for k in range(10):
            seed, x, y, u, h, t, overlap, rare, copies, truth = make(
                count, k, 30000 if timing else 0
            )
            d = ROOT / str(seed)
            d.mkdir()
            np.savez(d / "task.npz", x=x, y=y, tr=u, h=h, support=t, truth=truth)
            X = torch.tensor(2 * x - 1, dtype=torch.double)
            for budget in [32, 64]:
                path = d / str(budget)
                path.mkdir()
                tr = u[:budget]
                v = np.setdiff1d(J, tr % 256)
                assert not set(v) & set(tr % 256)
                base = {"seed": seed, "count": count, "budget": budget}
                start = time.perf_counter()
                r = relations(tr % 256, y[tr], seed)
                masks = {
                    name: torch.tensor(np.tile(z, (2, 2))) for name, z in r.items()
                }
                build = time.perf_counter() - start
                design.append(
                    dict(
                        **base,
                        rare=int(rare),
                        copies=copies,
                        width=int(t[0]).bit_count(),
                        overlap=overlap,
                        prior=y.mean(),
                        trainprior=y[tr].mean(),
                        build=build,
                        extra=(r["complete"] & ~r["combined"]).mean(),
                        difference=(r["complete"] != r["first"]).mean(),
                    )
                )
                for arm in np.random.default_rng(seed + 50).permutation(arms).tolist():
                    start = time.perf_counter()
                    loss, layers = fit(seed, X, tr, y[tr], masks, arm, path)
                    elapsed = time.perf_counter() - start
                    np.savez(path / f"{arm}trace.npz", loss=loss, layers=layers)
                    row, terms = measure(dict(**base, arm=arm), path, X, y, v, h, tr)
                    main.append(dict(**row, seconds=elapsed))
                    details.extend(terms)
        print(count, len(main), flush=True)
    save(prefix + "tasks", design)
    save(prefix + "scores", main)
    save(prefix + "regions", details)


if __name__ == "__main__":
    run()
