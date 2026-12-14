import time

import numpy as np

from conflicts.exact import masks, terms
from controller.base import ROOT, UNION, H, save, student, tasks
from controller.cycles import posterior


def best(g, pool, w):
    prob = w @ UNION[:, pool]
    loss = (prob + g[:, pool] * (1 - 2 * prob)).mean(1)
    i = loss.argmin()
    return loss[i], g[i]


def options(pool, u, y):
    w = posterior(UNION, u, y)
    risk, keep = best(H, pool, w)
    opt, expand = best(UNION, pool, w)
    actions = [("keep", -1), ("expand", -1)]
    values = [0.0, risk - opt - 0.005]
    tables = [(keep, keep), (expand, expand)]
    for name, items in [("acquire", pool[len(u) :]), ("review", u)]:
        for x in items:
            expected = 0.0
            states = []
            for label in [0, 1]:
                a = w * (UNION[:, x] == label)
                mass = a.sum()
                if mass:
                    cost, z = best(H, pool, a / mass)
                    expected += mass * cost
                    states.append(z)
                else:
                    states.append(None)
            actions.append((name, int(x)))
            values.append(risk - expected - 0.005)
            tables.append((states[0], states[1]))
    return actions, np.asarray(values), tables


def bonuses(actions, expand, u, y):
    e = H[:, u] != y
    mus, mcs = terms(e)
    b = np.zeros(len(actions))
    if mus:
        alternatives = H[np.isin(masks(e), mcs)]
        p = posterior(alternatives, u, y) @ alternatives
        err = int(masks((expand[u] != y)[None, :])[0])
        for i, (name, x) in enumerate(actions):
            if name == "expand":
                b[i] = np.mean([(err & m) == 0 for m in mus])
            if name == "review":
                bit = 1 << int(np.flatnonzero(u == x)[0])
                b[i] = np.mean(
                    [
                        np.mean([bool(bit & m) for m in entries])
                        for entries in [mus, mcs]
                    ]
                )
            if name == "acquire":
                b[i] = 4 * p[x] * (1 - p[x])
    return b, mus, mcs


def main():
    path = ROOT / "e3"
    path.mkdir()
    rows = []
    for seed, kind, truth, pool, test, flip in tasks():
        u = pool[:16]
        for src in ["clean", "noise"]:
            y = truth[u].copy()
            if src == "noise":
                y[flip] ^= 1
            start = time.perf_counter()
            actions, v, tables = options(pool, u, y)
            secs = time.perf_counter() - start
            start = time.perf_counter()
            bonus, mus, mcs = bonuses(actions, tables[1][0], u, y)
            cost = time.perf_counter() - start
            tag = f"{seed}-{src}"
            np.savez(path / (tag + ".npz"), v=v, bonus=bonus, u=u, mus=mus, mcs=mcs)
            for mode in ["prob", "formal"]:
                score = v + 0.01 * bonus if mode == "formal" else v
                choice = score.argmax()
                name, x = actions[choice]
                z = tables[choice][int(truth[x]) if x >= 0 else 0]
                assert z is not None
                from openworld.world import X

                p = student(seed, X, z, pool, path / (tag + "-" + mode + ".pt"))
                rows.append(
                    {
                        "seed": seed,
                        "kind": kind,
                        "source": src,
                        "mode": mode,
                        "mus": len(mus),
                        "mcs": len(mcs),
                        "action": name,
                        "x": x,
                        "reviewHit": int(
                            name == "review" and src == "noise" and x == u[flip]
                        ),
                        "read": int(x >= 0),
                        "expected": v[choice],
                        "bonus": bonus[choice],
                        "time": secs,
                        "formalSeconds": cost if mode == "formal" else 0,
                        "prior": (tables[0][0][test] != truth[test]).mean(),
                        "error": (z[test] != truth[test]).mean(),
                        "student": (p[test] != truth[test]).mean(),
                    }
                )
    save("decisions", rows)


if __name__ == "__main__":
    main()
