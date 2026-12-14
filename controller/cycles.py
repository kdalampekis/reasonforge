import time

import numpy as np
import torch

from acquisition.core import members, primes
from conflicts.exact import masks, terms
from controller.base import (
    ROOT,
    UNION,
    G,
    H,
    X,
    changes,
    fit,
    net,
    pred,
    save,
    tasks,
    teach,
)


def posterior(g, u, y):
    w = 0.06 ** (g[:, u] != y).sum(1) * 0.94 ** (g[:, u] == y).sum(1)
    return w / w.sum()


def route(mode, u, y, pool, p, mus):
    if not mus:
        return 4
    score = []
    for g in G:
        err = g[:, u] != y
        if mode == "prob":
            v = -np.mean(np.prod(np.where(err, 0.06, 0.94), 1))
        elif mode == "distance":
            v = (g[:, pool] != p[pool]).mean(1).min()
        else:
            e = masks(err)
            v = -np.mean([((e & m) == 0).any() for m in mus])
        score.append((v, len(g)))
    return min(range(4), key=score.__getitem__)


def explanation(p, u, y):
    start = time.perf_counter()
    reasons = primes(p)
    bad = [r for r in reasons if np.any(y[np.isin(u, members(r, u))] != r[2])]
    assert bool(bad) == bool(np.any(p[u] != y))
    neural = time.perf_counter() - start
    start = time.perf_counter()
    mus, mcs = terms(H[:, u] != y)
    return reasons, len(bad), mus, mcs, neural, time.perf_counter() - start


def main():
    path = ROOT / "e2"
    path.mkdir()
    rows = []
    for seed, kind, truth, pool, test, _ in tasks():
        d = path / str(seed)
        d.mkdir()
        initial = pool[:16]
        parent = net(seed)
        fit(parent, X, dict(zip(initial, truth[initial], strict=True)), 80)
        torch.save(parent.state_dict(), d / "parent.pt")
        for mode in ["all", "distance", "prob", "verified"]:
            u = initial.copy()
            m = net(seed)
            m.load_state_dict(parent.state_dict())
            p = pred(m)
            first = p.copy()
            for t in range(1, 4):
                start = time.perf_counter()
                prob = posterior(UNION, u, truth[u]) @ UNION
                available = pool[~np.isin(pool, u)]
                i = available[np.argmax(np.abs(p[available] - prob[available]))]
                u = np.r_[u, i]
                y = truth[u]
                query = time.perf_counter() - start
                before, bad, mus, mcs, neural, symbolic = explanation(p, u, y)
                start = time.perf_counter()
                if mode == "verified":
                    j = -1
                    target = truth[u]
                    xx = np.r_[u, u[p[u] != y]]
                    opt = torch.optim.Adam(m.parameters(), lr=0.04)
                    for _ in range(40):
                        opt.zero_grad()
                        loss = torch.nn.functional.binary_cross_entropy_with_logits(
                            m(X[xx]).flatten(),
                            torch.tensor(truth[xx], dtype=torch.double),
                        )
                        loss.backward()
                        opt.step()
                else:
                    j = route(mode, u, y, pool, p, mus)
                    target = teach((G + [H])[j], u, y, pool, p)
                    fit(
                        m, X, dict(zip(pool, target[pool].astype(int), strict=True)), 40
                    )
                elapsed = time.perf_counter() - start
                z = pred(m)
                after, bad2, mus2, mcs2, n2, s2 = explanation(z, u, y)
                assert mus == mus2 and mcs == mcs2
                tag = f"{mode}{t}"
                torch.save(m.state_dict(), d / (tag + ".pt"))
                np.savez(
                    d / (tag + ".npz"),
                    before=before,
                    after=after,
                    u=u,
                    mus=mus,
                    mcs=mcs,
                    target=target,
                    pred=z,
                )
                rows.append(
                    dict(
                        seed=seed,
                        kind=kind,
                        mode=mode,
                        t=t,
                        i=i,
                        wrong=int(p[i] != y[-1]),
                        bad=bad,
                        after=bad2,
                        mus=len(mus),
                        choice=j,
                        initialLoss=(
                            (first[test] == truth[test]) & (z[test] != truth[test])
                        ).sum(),
                        query=query,
                        neural=neural + n2,
                        symbolic=symbolic + s2,
                        train=elapsed,
                        **changes(z, p, truth, test),
                    )
                )
                p = z
    save("cycles", rows)


if __name__ == "__main__":
    main()
