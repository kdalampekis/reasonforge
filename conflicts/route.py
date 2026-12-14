import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from conflicts.exact import extract
from conflicts.prior import save
from openworld.world import HIDDEN, ROOT, B, H, I, X, fit, grammar, net, targets

LOCAL = Path("artifacts/lr16")


def grammars():
    xor = [*H]
    for a, b in combinations(range(5), 2):
        z = B[:, a] ^ B[:, b]
        xor.append(z)
        xor.extend(z | B[:, c] for c in range(5) if c not in (a, b))
    # Remove XOR forms injected by the general LR-15 helper into width-three grammars.
    inter = grammar(5, 3, 2)
    inter = inter[
        np.logical_and.reduce(
            [(inter <= inter[:, I | (1 << i)]).all(1) for i in range(5)]
        )
    ]
    return [
        grammar(5, 2, 3),
        inter,
        np.unique(np.array(xor, bool), axis=0),
        grammar(6, 2, 2),
    ]


G = grammars()
NAMES = ["extra", "interaction", "xor", "sensor"]


def rank(u, y, pool, p, b):
    mus = b["mus"]
    scores = []
    for g in G:
        q = (g[:, I % 32].astype(float) + g[:, I % 32 + 32]) / 2
        obs = np.where(y, q[:, u], 1 - q[:, u])
        distance = np.abs(q[:, pool] - p[pool]).mean(1)
        e = (obs == 0) @ (1 << np.arange(len(u)))
        coverage = {a: int(((e & a) == 0).any()) for a in mus}
        scores.append(
            [
                len(g),
                distance.min(),
                -coverage[b["minimum"][0]] if mus else 0,
                -sum(coverage.values()) / max(1, len(mus)),
                -np.prod(0.1 + 0.8 * obs, axis=1).mean(),
            ]
        )
    size, dist, single, allmus, prob = np.array(scores).T
    values = {
        "ordinary": np.arange(4),
        "size": size,
        "distance": dist,
        "single": single,
        "all": allmus,
        "prob": prob,
        "hybrid": allmus + dist,
    }
    return {name: np.lexsort((size, v)) for name, v in values.items()}


def assess(seed, kind, source, u, y, pool, p, truth, test, b):
    start = time.perf_counter()
    orders = rank(u, y, pool, p, b)
    seconds = time.perf_counter() - start
    teachers = []
    misses = []
    for g in [*G, H]:
        e = (g[:, u] != y).sum(1)
        j = np.lexsort(((g[:, pool] != p[pool]).sum(1), e))[0]
        teachers.append(g[j])
        misses.append(int(e[j]))
    collision = any(
        y[i] != y[j] and u[i] % 32 == u[j] % 32 for i, j in combinations(range(16), 2)
    )
    violates = any(
        y[i] and not y[j] and (u[i] & u[j] & 31) == u[i] % 32
        for i in range(16)
        for j in range(16)
    )
    possible = [NAMES[j] for j in range(4) if misses[j] == 0]
    key = {"seed": seed, "kind": kind, "source": source}
    diagnosis = dict(
        **key,
        mus=len(b["mus"]),
        collision=int(collision),
        violates=int(violates),
        possible="|".join(possible),
        options=len(possible),
        time=seconds,
    )
    results = []
    chosen = {}
    for name, order in orders.items():
        j = order[0] if b["mus"] else 4
        teacher = teachers[j]
        chosen[name] = teacher
        prefix = next((i + 1 for i, z in enumerate(order) if not misses[z]), 5)
        results.append(
            dict(
                **key,
                method=name,
                choice=(NAMES + ["initial"])[j],
                size=len((G + [H])[j]),
                miss=misses[j],
                prefix=prefix if b["mus"] else 0,
                error=(teacher[test] != truth[test]).mean(),
            )
        )
    return diagnosis, results, chosen


def fresh():
    old = {y.astype(bool).tobytes() for _, _, y, _, _ in targets()}
    old.update(y.tobytes() for y in H)
    for kind, g in enumerate(G):
        opts = [y for y in g if y.tobytes() not in old]
        for k, j in enumerate(
            np.random.default_rng(160 + kind).choice(len(opts), 10, replace=False)
        ):
            old.add(opts[j].tobytes())
            yield 16001 + kind * 10 + k, NAMES[kind], opts[j].astype(int)


def main():
    LOCAL.mkdir()
    data = json.loads(Path("conflicts/proofs.json").read_text())
    diag = []
    rows = []
    neural = []
    for seed, kind, truth, pool, test in targets():
        with np.load(ROOT / str(seed) / "hybrid.npz") as f:
            b = data[str(seed) + "/hybrid"]
            a, r, _ = assess(
                seed,
                kind,
                "lr15",
                f["u"],
                f["labels"],
                pool,
                f["z"][-1] > 0,
                truth,
                test,
                b,
            )
            diag.append(a)
            rows.extend(r)
    for seed, kind, truth in fresh():
        rng = np.random.default_rng(seed)
        ids = rng.permutation(64)
        pool, test, u = ids[:48], ids[48:], ids[:16]
        for source in ["clean", "noise"]:
            folder = LOCAL / f"{seed}-{source}"
            folder.mkdir()
            y = truth[u].copy()
            if source == "noise":
                y[rng.integers(16)] ^= 1
            m = net(seed)
            fit(m, HIDDEN, dict(zip(u, y, strict=True)), 80)
            torch.save(m.state_dict(), folder / "parent.pt")
            p = m(HIDDEN).detach().numpy().flatten() > 0
            b = extract(H[:, u] != y)
            a, r, chosen = assess(seed, kind, source, u, y, pool, p, truth, test, b)
            diag.append(a)
            rows.extend(r)
            np.savez(
                folder / "audit.npz",
                truth=truth,
                u=u,
                y=y,
                pool=pool,
                test=test,
                p=p,
                **chosen,
            )
            (folder / "proof.json").write_text(json.dumps(b))
            for item in r:
                name = item["method"]
                if name not in ["distance", "all"]:
                    continue
                x = X if item["choice"] == "sensor" else HIDDEN
                student = net(seed + 1000)
                start = time.perf_counter()
                fit(
                    student,
                    x,
                    dict(zip(pool, chosen[name][pool].astype(int), strict=True)),
                    80,
                )
                elapsed = time.perf_counter() - start
                torch.save(student.state_dict(), folder / (name + ".pt"))
                pred = student(x).detach().numpy().flatten() > 0
                good = p[test] == truth[test]
                neural.append(
                    {
                        "seed": seed,
                        "kind": kind,
                        "source": source,
                        "method": name,
                        "parent": 1 - good.mean(),
                        "error": (pred[test] != truth[test]).mean(),
                        "correct": good.sum(),
                        "lost": (good & (pred[test] != truth[test])).sum(),
                        "seconds": elapsed,
                    }
                )
    save("diagnosis", diag)
    save("routing", rows)
    save("students", neural)


if __name__ == "__main__":
    main()
