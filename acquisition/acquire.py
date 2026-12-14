import time

import numpy as np
import torch

from acquisition.core import (
    ARMS,
    ROOT,
    TARGETS,
    F,
    logits,
    members,
    net,
    posterior,
    primes,
    save,
    select,
    state,
    train,
    version,
)


def teach(pool, d, original, y, rule):
    start = time.perf_counter()
    v = version(d)
    events = []
    certified = []
    if rule:
        candidates = [
            r
            for r in original
            if state(r, pool, d) in ("partial", "unknown") and len(members(r, pool))
        ]

        def order(r):
            return posterior(r, pool, v), len(set(members(r, pool)) - set(d)), tuple(r)

        for r in sorted(candidates, key=order):
            if len(d) == 16:
                break
            if state(r, pool, d) in ("legitimate", "defective"):
                continue
            region = members(r, pool)
            before = len(d)
            for j in region:
                if j in d:
                    continue
                d[int(j)] = int(y[j])
                if y[j] != r[2] or len(d) == 16:
                    break
            result = state(r, pool, d)
            events.append(
                {
                    "mask": r[0],
                    "value": r[1],
                    "claim": r[2],
                    "answer": result,
                    "reads": len(d) - before,
                    "last": list(d)[-1],
                }
            )
        for r in original:
            if state(r, pool, d) == "legitimate":
                certified.extend(members(r, pool))
    while len(d) < 16:
        i, _ = select("entropy", np.zeros(64), d, pool, version(d), None)
        d[i] = int(y[i])
        events.append(
            {
                "mask": -1,
                "value": -1,
                "claim": -1,
                "answer": "point",
                "reads": 1,
                "last": i,
            }
        )
    return events, sorted(set(certified)), time.perf_counter() - start


def main():
    ROOT.mkdir()
    rows = []
    traces: list[dict] = []
    answers: list[dict] = []
    batch = []
    cohort = []
    for block, target in enumerate(TARGETS):
        seed = 12001 + block
        y = F[target]
        order = np.random.default_rng(seed).permutation(64)
        pool, test = order[:48], order[48:]
        init = {int(i): int(y[i]) for i in pool[:8]}
        parent = net(seed)
        train(parent, init, 40)
        z0 = logits(parent)
        original = [r for r in primes(z0 > 0) if len(members(r, pool))]
        path = ROOT / str(seed)
        path.mkdir()
        torch.save(parent.state_dict(), path / "parent.pt")
        np.savez(
            path / "split.npz",
            pool=pool,
            test=test,
            target=target,
            original=original,
            z=z0,
        )
        for r in original:
            cohort.append(
                {
                    "seed": seed,
                    "mask": r[0],
                    "value": r[1],
                    "claim": r[2],
                    "mass": len(members(r, pool)) / 48,
                    "prior": posterior(r, pool, version(init)),
                    "initial": state(r, pool, init),
                }
            )
        for rule in [True, False]:
            d = init.copy()
            events, cert, seconds = teach(pool, d, original, y, rule)
            name = "rules" if rule else "points"
            answers.extend(dict(seed=seed, method=name, **e) for e in events)
            batch.append(
                {
                    "seed": seed,
                    "method": name,
                    "seconds": seconds,
                    "calls": len(events),
                    "versions": len(version(d)),
                    "certified": len(cert),
                }
            )
            np.savez(
                path / (name + ".npz"),
                u=list(d),
                labels=list(d.values()),
                cert=np.array(cert, dtype=int),
            )
        for mode in ARMS:
            m = net(seed)
            m.load_state_dict(parent.state_dict())
            d = init.copy()
            rng = np.random.default_rng(seed + 50)
            hist = []
            for step in range(9):
                z = logits(m)
                hist.append(z)
                v = version(d)
                status = [state(r, pool, d) for r in original]
                key: dict = {"seed": seed, "mode": mode, "step": step}
                rows.append(
                    dict(
                        **key,
                        versions=len(v),
                        terms=len(primes(z > 0)),
                        **{
                            k: status.count(k)
                            for k in ["unknown", "partial", "legitimate", "defective"]
                        },
                    )
                )
                if step == 8:
                    break
                start = time.perf_counter()
                i, detail = select(mode, z, d, pool, v, rng)
                cost = time.perf_counter() - start
                d[i] = int(y[i])
                start = time.perf_counter()
                train(m, d, 10)
                traces.append(
                    dict(
                        **key,
                        query=i,
                        label=d[i],
                        mistake=int((z[i] > 0) != d[i]),
                        selectSeconds=cost,
                        trainSeconds=time.perf_counter() - start,
                        **detail,
                    )
                )
            np.savez(
                path / (mode + ".npz"), u=list(d), labels=list(d.values()), hist=hist
            )
            torch.save(m.state_dict(), path / (mode + ".pt"))
        if block % 10 == 9:
            print(block + 1, flush=True)
    save("status", rows)
    save("queries", traces)
    save("answers", answers)
    save("batch", batch)
    save("cohort", cohort)


if __name__ == "__main__":
    main()
