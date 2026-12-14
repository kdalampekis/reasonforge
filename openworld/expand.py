import time
from itertools import combinations

import numpy as np
import torch

from acquisition.core import B, I, X, net, primes
from openworld.prior import save
from openworld.world import HIDDEN, ROOT, G, H, L, errors, fit


def edit(p, d, n):
    # Edit a DNF with one term for each positive prime.
    terms = primes(p)
    pos = terms[terms[:, 2] == 1]
    active = (I[:, None] & pos[:, 0]) == pos[:, 1]
    total = active.sum(1)
    assert np.array_equal(total > 0, p)
    proposals: dict = {}

    def add(x, name):
        proposals.setdefault(x.tobytes(), (x, name))

    for x, y in d.items():
        if y == p[x]:
            continue
        if y == 0:
            for j in np.flatnonzero(active[x]):
                other = total > active[:, j]
                add(other, "remove")
                free = [i for i in range(n) if not pos[j, 0] & (1 << i)]
                for a in free:
                    add(other | (active[:, j] & (B[:, a] != B[x, a])), "literal")
                for a, b in combinations(free, 2):
                    add(
                        other
                        | (
                            active[:, j] & ((B[:, a] != B[x, a]) | (B[:, b] != B[x, b]))
                        ),
                        "split",
                    )
        else:
            for mask in range(1, 1 << n):
                if mask.bit_count() <= 2:
                    add(p | ((I & mask) == (x & mask)), "alternative")
            for a, b in combinations(range(n), 2):
                if B[x, a] != B[x, b]:
                    add(p | (B[:, a] != B[:, b]), "interaction")
    return list(proposals.values())


def compile_table(p):
    terms = primes(p)
    m, a, _ = terms[terms[:, 2] == 1].T
    w = torch.tensor(B[m] * (2 * B[a] - 1), dtype=torch.double)
    h = X @ w.T + torch.tensor(1 - B[m].sum(1))
    z = ((h > 0).double().sum(1) > 0.5).numpy()
    assert np.array_equal(z, p)
    return z, len(m)


def expand(p, d, pool):
    start = time.perf_counter()
    reveal = any(d[i] != d.get(i ^ 32, d[i]) for i in d)
    reject = errors(H, d).min() > 0
    base = (L if reveal else G) if reject else H
    edits = edit(p, d, 6 if reveal else 5) if reject else []
    keys = {z.tobytes(): i for i, z in enumerate(base)}
    rows = list(base)
    ids = []
    for z, _ in edits:
        idx = keys.setdefault(z.tobytes(), len(rows))
        if idx == len(rows):
            rows.append(z)
        ids.append(idx)
    tables = np.stack(rows)
    # Simplicity proxy uses number of boundary edges, then positive volume.
    boundary = sum((tables != tables[:, I ^ (1 << i)]).sum(1) for i in range(6))
    simple = np.lexsort((tables.sum(1), boundary))
    distance = (tables[:, pool] != p[pool]).sum(1)
    near = np.argsort(distance, kind="stable")
    guided = np.array(list(dict.fromkeys([*ids, *near])))
    gen = time.perf_counter() - start
    e = errors(tables, d)
    idx = np.lexsort((distance, e))[0]
    best = tables[e == e.min()]
    costs = []
    for mode, order in [("simple", simple), ("near", near), ("reason", guided)]:
        ix = order[:32]
        ok = np.flatnonzero(e[ix] == 0)
        chosen = ix[ok[0]] if len(ok) else ix[e[ix].argmin()]
        costs.append(
            {
                "mode": mode,
                "found": int(len(ok) > 0),
                "checks": ok[0] + 1 if len(ok) else len(ix),
                "miss": e[chosen],
                "choice": chosen,
            }
        )
    return (
        tables,
        idx,
        best,
        costs,
        {
            "reveal": int(reveal),
            "reject": int(reject),
            "grammar": len(base),
            "proposals": len(edits),
            "unique": len(tables) - len(base),
            "misses": e[idx],
            "baseMiss": e[: len(base)].min(),
            "tied": len(best),
            "seconds": gen,
        },
    )


def main():
    candidates: list[dict] = []
    selection = []
    transfer = []
    for path in sorted(ROOT.iterdir()):
        seed = int(path.name)
        pool = np.load(path / "task.npz")["pool"]
        for source in ["entropy", "hybrid"]:
            f = np.load(path / (source + ".npz"))
            d = dict(zip(f["u"], f["labels"], strict=True))
            p = f["z"][-1] > 0
            tables, idx, best, costs, info = expand(p, d, pool)
            selection.append(dict(seed=seed, source=source, **info))
            candidates.extend(dict(seed=seed, source=source, **r) for r in costs)
            np.savez(
                path / (source + "search.npz"),
                spec=tables[idx],
                selected=tables[[r["choice"] for r in costs]],
            )
        x = X if info["reveal"] else HIDDEN
        teacher = tables[idx]
        direct, width = compile_table(teacher)
        fixed = best.max(0) == best.min(0)
        outputs: dict = {}
        for method in ["full", "replay", "distill", "direct", "residual", "hybrid"]:
            start = time.perf_counter()
            if method == "direct":
                pred = direct
            elif method == "hybrid":
                pred = np.where(fixed, teacher, outputs["replay"])
            else:
                m = net(seed)
                if method == "replay":
                    m.load_state_dict(torch.load(path / "hybrid.pt", weights_only=True))
                labels = (
                    dict(zip(pool, teacher[pool].astype(int), strict=True))
                    if method == "distill"
                    else d
                )
                offset = torch.tensor(f["z"][-1]) if method == "residual" else None
                fit(m, x, labels, 80, offset)
                pred = (
                    m(x).detach().flatten() + (0 if offset is None else offset)
                ).numpy() > 0
                torch.save(m.state_dict(), path / ("out" + method + ".pt"))
            outputs[method] = pred
            transfer.append(
                {
                    "seed": seed,
                    "method": method,
                    "width": width,
                    "seconds": time.perf_counter() - start,
                    "miss": (pred[list(d)] != list(d.values())).sum(),
                    "agreement": (pred == teacher).mean(),
                }
            )
        np.savez(path / "outputs.npz", **outputs)
    save("search", selection)
    save("ordering", candidates)
    save("integration", transfer)


if __name__ == "__main__":
    main()
