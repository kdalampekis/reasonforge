import time

import numpy as np
import z3

from acquisition.core import (
    ARMS,
    FORM,
    ROOT,
    F,
    I,
    entropy,
    members,
    primes,
    save,
    state,
    version,
)


def circuit(d, region, c):
    # Uniform sum over hypotheses of products of literal evidence indicators.
    w = np.ones(len(F))
    for i, y in d.items():
        w *= F[:, i] == y
    if w.sum() == 0:
        raise ValueError("inconsistent evidence")
    evidence = w.sum()
    for i in region:
        w *= F[:, i] == c
    return w.sum() / evidence


def check(original, target, pool, d, seed):
    x = z3.BitVec("assignment", 6)
    formula = z3.Or(*[(x & int(m)) == int(a) for m, a in FORM[target]])
    s = z3.Solver()
    s.add(z3.Or(*[x == int(i) for i in pool]))
    y = F[target]
    rows = []
    for r in original:
        m, a, c = map(int, r)
        region = members(r, pool)
        assert len(region)
        start = time.perf_counter()
        s.push()
        s.add((x & m) == a, formula != bool(c))
        ans = s.check()
        assert ans in [z3.sat, z3.unsat]
        witness = -1
        if ans == z3.sat:
            witness = s.model()[x].as_long()
            assert witness in region and y[witness] != c
        s.pop()
        cost = time.perf_counter() - start
        valid = bool((y[region] == c).all())
        assert valid == (ans == z3.unsat)
        rows.append(
            {
                "seed": seed,
                "mask": m,
                "value": a,
                "claim": c,
                "valid": int(valid),
                "witness": witness,
                "solver": str(ans),
                "seconds": cost,
                "prob": circuit(d, region, c),
                "globalValid": int((y[members(r, I)] == c).all()),
            }
        )
    return rows


def main():
    results = []
    proofs = []
    teaching = []
    types = []
    limits = []
    motion = []
    for path in sorted(ROOT.iterdir()):
        seed = int(path.name)
        with np.load(path / "split.npz") as data:
            target = int(data["target"])
            y = F[target]
            pool, test, original = data["pool"], data["test"], data["original"]
            initial = data["z"] > 0
        d = dict(zip(pool[:8], y[pool[:8]], strict=True))
        proofs.extend(check(original, target, pool, d, seed))
        # Separate oracle probes. Both endpoints are charged, no supervision is reused.
        for j in range(6):
            bit = 1 << j
            pairs = [
                (int(i), int(i ^ bit)) for i in pool if not i & bit and i ^ bit in pool
            ]
            assert pairs
            for kind in ["pair", "feature"]:
                start = time.perf_counter()
                for k, (a, b) in enumerate(pairs):
                    same = y[a] == y[b]
                    if kind == "pair" or not same:
                        break
                types.append(
                    {
                        "seed": seed,
                        "feature": j,
                        "kind": kind,
                        "a": a,
                        "b": b,
                        "reads": 2 * (k + 1),
                        "same": int(same),
                        "seconds": time.perf_counter() - start,
                    }
                )
        for mode in ARMS:
            with np.load(path / (mode + ".npz")) as data:
                u = data["u"]
                hist = data["hist"]
                assert (
                    len(set(u)) == 16
                    and set(u) <= set(pool)
                    and np.array_equal(y[u], data["labels"])
                )
                for t, z in enumerate(hist):
                    seen = dict(zip(u[: 8 + t], y[u[: 8 + t]], strict=True))
                    p = z > 0
                    q = primes(p)
                    results.append(
                        {
                            "seed": seed,
                            "mode": mode,
                            "step": t,
                            "error": (p[test] != y[test]).mean(),
                            "poolError": (p[pool] != y[pool]).mean(),
                            "bits": np.log2(len(version(seen))),
                            "false": sum(
                                np.any(y[members(r, pool)] != r[2]) for r in q
                            ),
                            "terms": sum(len(members(r, pool)) > 0 for r in q),
                        }
                    )
                    if t < 8:
                        i = int(u[t + 8])
                        V = version(seen)
                        h = entropy(V.mean(0))
                        remaining = np.setdiff1d(pool, u[: 8 + t])
                        nxt = {**seen, i: y[i]}
                        motion.append(
                            {
                                "seed": seed,
                                "mode": mode,
                                "step": t,
                                "regret": h[remaining].max() - h[i],
                                "newDefects": sum(
                                    state(r, pool, seen) != "defective"
                                    and state(r, pool, nxt) == "defective"
                                    for r in original
                                ),
                            }
                        )
        with np.load(path / "outputs.npz") as models:
            for key in models.files:
                p = models[key]
                teaching.append(
                    {
                        "seed": seed,
                        "source": key[:6] if key.startswith("points") else "rules",
                        "arm": key[6:] if key.startswith("points") else key[5:],
                        "error": (p[test] != y[test]).mean(),
                        "initial": (initial[test] != y[test]).mean(),
                    }
                )
        # Adversarial misspecification. Alter one unseen bit where every surviving hypothesis agrees, if possible.
        V = version(d)
        forced = pool[8:][np.ptp(V[:, pool[8:]].astype(int), axis=0) == 0]
        if len(forced):
            i = int(forced[0])
            assert not len(version({**d, i: 1 - int(y[i])}))
            limits.append({"seed": seed, "i": i, "misled": 1, "priorAgreement": len(V)})
        else:
            limits.append(
                {"seed": seed, "i": -1, "misled": 0, "priorAgreement": len(V)}
            )
    for name, z in [
        ("performance", results),
        ("proofs", proofs),
        ("transfer", teaching),
        ("relations", types),
        ("limits", limits),
        ("motion", motion),
    ]:
        save(name, z)


if __name__ == "__main__":
    main()
