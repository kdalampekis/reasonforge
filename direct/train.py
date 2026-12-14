import json
import time
from copy import deepcopy

import numpy as np
import torch

from acquisition.core import net
from direct.engine import (
    ARMS,
    MENU,
    ROOT,
    I,
    X,
    acquire,
    cover,
    legitimate,
    panel,
    predict,
    primes,
    stats,
    step,
)


def choose(m, kind, u, y, pool, rules, bit, r, novel, seed):
    p = predict(m)
    choices = MENU if kind in ["formal", "constrained"] else [kind]
    records = []
    candidates = []
    for option in choices:
        candidate = deepcopy(m)
        projected = step(candidate, u, y, pool, rules, bit, option, r, novel, seed)
        a = predict(candidate)
        metrics = stats(p, a, pool, u, y, rules, bit)
        fix, lost, keep, refute, construct, migrate = metrics
        bce = float(
            torch.nn.functional.softplus(
                -candidate(X[u]).detach().flatten() * torch.tensor(2 * y - 1)
            ).mean()
        )
        base = fix - 2 * lost - 0.1 * bce
        score = base + keep + 0.5 * refute + construct - 0.5 * migrate
        records.append([float(base), float(score), projected, *map(int, metrics)])
        candidates.append(candidate)
    j = int(np.argmax(np.array(records)[:, int(kind == "formal")]))
    return candidates[j], choices[j], records


def main():
    ROOT.mkdir()
    for seed, truth, pool, init, rules, bits in panel():
        d = ROOT / str(seed)
        d.mkdir()
        torch.save(net(seed).state_dict(), d / "start.pt")
        parent = net(seed)
        bit = bits[0]
        step(
            parent,
            init,
            truth[init],
            pool,
            rules,
            bit,
            "ordinary",
            primes(predict(parent)),
            [],
            seed,
            16,
        )
        torch.save(parent.state_dict(), d / "parent.pt")
        initial = primes(predict(parent))
        order = pool[~np.isin(pool, init)]
        np.savez(
            d / "setup.npz",
            pool=pool,
            init=init,
            rules=rules,
            bits=bits,
            initial=initial,
        )
        for regime in ["fixed", "active"]:
            for arm in ARMS:
                m = deepcopy(parent)
                u = init.copy()
                prev = initial
                for t in range(1, 5):
                    start = time.perf_counter()
                    p = predict(m)
                    fresh = primes(p)
                    r = initial if arm == "frozen" else fresh
                    if arm == "single":
                        r = r[[np.argmax(cover(r)[:, u].sum(1))]]
                    novel = np.array(
                        [
                            z
                            for z in fresh[legitimate(fresh, rules)]
                            if not np.any((prev == z).all(1))
                        ]
                    )
                    key = seed * 10 + t
                    if regime == "fixed" or arm == "ordinary":
                        query = order[(t - 1) * 3 : t * 3]
                    else:
                        query = acquire(arm, m, u, truth[u], pool, r, bit, key)
                    assert not np.isin(query, u).any() and np.isin(query, pool).all()
                    u = np.r_[u, query]
                    before = time.perf_counter()
                    m, choice, records = choose(
                        m, arm, u, truth[u], pool, rules, bit, r, novel, key
                    )
                    elapsed = time.perf_counter() - before
                    z = predict(m)
                    after = primes(z)
                    total = time.perf_counter() - start
                    path = d / f"{regime}-{arm}-{t}"
                    torch.save(m.state_dict(), path.with_suffix(".pt"))
                    np.savez(
                        path.with_suffix(".npz"),
                        u=u,
                        pred=z,
                        after=after,
                        novel=novel,
                        choice=choice,
                        records=records,
                        total=total,
                        optimization=elapsed,
                    )
                    prev = fresh
    print("complete", seed)


def toy():
    # Two unary detectors with exact OR at the decision threshold.
    m = net(18000)
    with torch.no_grad():
        for v in m.parameters():
            v.zero_()
        m[0].weight[0, 0] = 1
        m[0].weight[1, 2] = 1
        m[2].weight[0, :2] = 1
        m[2].bias.fill_(0.75)
    a, b, c = [(I & k) > 0 for k in [1, 2, 4]]
    assert np.array_equal(predict(m), a | c)
    y = a | b
    d = ROOT / "toy"
    d.mkdir()
    torch.save(m.state_dict(), d / "parent.pt")
    rows = []
    for mode in [
        "preserve",
        "invalidate",
        "region",
        "construct",
        "independence",
        "combined",
    ]:
        f = deepcopy(m)
        for t in range(33):
            p = predict(f)
            rows.append(
                [
                    mode,
                    t,
                    bool(p[a].all()),
                    bool(p[b].all()),
                    bool(p[c].all()),
                    int(sum(p != y)),
                    int(sum(p != p[I ^ 4]) // 2),
                ]
            )
            if t == 32:
                break
            z = f(X).flatten()
            loss = torch.nn.functional.softplus(
                -z * torch.tensor(2 * y.astype(int) - 1)
            )
            terms = [
                loss[a].amax(),
                loss[4],
                loss[c].amax(),
                loss[b].amax(),
                (z.sigmoid() - z[I ^ 4].sigmoid()).square().mean(),
            ]
            obj = (
                sum(terms)
                if mode == "combined"
                else terms[
                    [
                        "preserve",
                        "invalidate",
                        "region",
                        "construct",
                        "independence",
                    ].index(mode)
                ]
            )
            f.zero_grad()
            obj.backward()
            with torch.no_grad():
                for v in f.parameters():
                    v.add_(v.grad, alpha=-0.2)
        torch.save(f.state_dict(), d / (mode + ".pt"))
    (d / "trace.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
    toy()
