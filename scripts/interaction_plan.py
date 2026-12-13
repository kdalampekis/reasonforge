"""Decision 043 A only. Outcome-blind construction and independent replay."""

import itertools
from pathlib import Path

import numpy as np
import torch
from iteration_audit import read
from utility_train import ARCHS, ROOT, SEEDS, model
from utility_verify import check_pool, check_seal, independent_truth

from reasonforge.core import digest, environment
from reasonforge.integration import utility as u
from reasonforge.memory import atomic

OUT = Path("results/interaction")
STORE = Path("artifacts/interaction_043a")
DEV = ROOT / "development"
PLAN = OUT / "plan.json"
SELECTOR = Path("results/utility/selector.json")
PROTOCOL = Path("docs/decisions/043-conditional-utility.md")
PIN = "a3a5fd264ee8da134fd598843ed6f7462e690205a7115d28908244a38e3e6684"


def rng(seed, depth, stream):
    return np.random.default_rng(np.random.SeedSequence([430, 1, seed, depth, stream]))


def sample(c, seed, depth):
    keys = {}

    def draw(items, stream):
        v = rng(seed, depth, stream).random(len(items)).tolist()
        keys[str(stream)] = v
        return [i for _, i in sorted(zip(v, items, strict=True))]

    a = c[:, 0].tolist()
    sig = [(int(u.labels(i)), int(i ^ j).bit_count(), int(m)) for i, j, m in c]
    ids = list(range(len(a)))
    mates = [[j for j in ids if a[j] == a[i] and j != i] for i in ids]
    triples = [
        (r, n, y)
        for r in ids
        for n in ids
        if a[r] != a[n]
        and sig[r] == sig[n]
        and len(a) - len(mates[r]) - len(mates[n]) - 2 >= 6
        for y in mates[r]
    ]
    perm = draw(ids, 1)
    first = perm[:8] if len(a) >= 8 else []
    second = []
    if triples:
        r, n, y = draw(triples, 2)[0]
        second = [r, n, y, *draw([i for i in ids if a[i] not in (a[r], a[n])], 3)[:6]]
    return {
        "seed": seed,
        "depth": depth,
        "keys": keys,
        "pool": c.tolist(),
        "classes": u.labels(c[:, 1]).tolist(),
        "masks": (c[:, 0] ^ c[:, 1]).tolist(),
        "eligible": len(triples),
        "A1": first,
        "A2": second,
    }


def replay(p):
    c = p["pool"]
    ids = range(len(c))
    for stream, keys in p["keys"].items():
        assert (
            rng(p["seed"], p["depth"], int(stream)).random(len(keys)).tolist() == keys
        )
    keys = p["keys"]
    assert len(keys["1"]) == len(c)
    assert p["A1"] == (
        sorted(ids, key=keys["1"].__getitem__)[:8] if len(c) >= 8 else []
    )
    triples = []
    for r, n, y in itertools.permutations(ids, 3):
        a, b, m = c[r]
        i, j, k = c[n]
        if (
            a == i
            or a != c[y][0]
            or m != k
            or p["classes"][r] != p["classes"][n]
            or (a ^ b).bit_count() != (i ^ j).bit_count()
        ):
            continue
        if sum(v[0] != a and v[0] != i for v in c) >= 6:
            triples.append((r, n, y))
    assert len(triples) == p["eligible"]
    if not triples:
        assert not p["A2"]
        return
    assert len(keys["2"]) == len(triples)
    r, n, y = triples[np.argmin(keys["2"])]
    other = [i for i in ids if c[i][0] != c[r][0] and c[i][0] != c[n][0]]
    assert len(other) == len(keys["3"])
    assert p["A2"] == [
        r,
        n,
        y,
        *[other[j] for j in np.argsort(keys["3"], kind="stable")[:6]],
    ]


def jobs(p):
    sets = {}
    if p["A1"]:
        x, y, *rest = p["A1"]
        sets.update(
            {
                "xy": [x, y],
                "R": rest,
                "Rx": [*rest, x],
                "Ry": [*rest, y],
                "Rxy": p["A1"],
            }
        )
    if p["A2"]:
        r, n, y, *fill = p["A2"]
        for label, i in [("repeat", r), ("new", n)]:
            for rule in ("standard", "projected"):
                sets[label + "_" + rule] = [i, y, *fill]
    return {name: sorted(s) for name, s in sets.items()}


def verify_dev():
    assert digest(SELECTOR.read_bytes()) == PIN
    data = check_seal("development")
    assert all(Path(k).is_relative_to(DEV) for k in data["artifacts"])
    return data


def build():
    verify_dev()
    parents = []
    train, repair, _ = u.partition("development")
    for seed in SEEDS["development"]:
        path = DEV / str(seed)
        with np.load(path / "inputs.npz") as z:
            perm, centers = z["perm"], z["centers"]
            assert (
                np.isin(z["draws"] % 1024, train).all()
                and np.isin(centers % 1024, repair).all()
            )
            assert len(set(centers % 1024)) == len(centers)
        for depth, arch in enumerate(ARCHS):
            events = read(path / "done.json")["logs"][arch]["events"]
            c = u.pool(events)
            p = sample(c, seed, depth)
            replay(p)
            assert p["classes"] == independent_truth(c[:, 1]).tolist()
            net = model(arch, seed)
            check_pool(
                net,
                path / arch / "parent.pt",
                read(path / "done.json")["logs"][arch],
                perm,
                centers,
                np.r_[train, repair],
            )
            assert (
                events,
                read(path / "done.json")["logs"][arch]["queries"],
            ) == u.acquire(net, perm, centers, np.r_[train, repair], seed)
            p["jobs"] = jobs(p)
            parents.append(p)
    count = sum(len(p["jobs"]) for p in parents)
    assert count <= 216 and len(parents) == 24
    return {
        "parents": parents,
        "repairs": count,
        "steps": 40 * count,
        "selector": PIN,
        "protocol": digest(PROTOCOL.read_bytes()),
        "environment": environment(),
        "planner": digest(Path(__file__).read_bytes()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PLAN.exists()
    OUT.mkdir(exist_ok=True, parents=True)
    plan = build()
    atomic(PLAN, plan)
    print(
        plan["repairs"],
        plan["steps"],
        [
            (p["seed"], p["depth"], p["eligible"], len(p["pool"]))
            for p in plan["parents"]
        ],
    )
