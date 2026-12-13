"""Check provenance, evidence and selector without reading transfer assessment outcomes."""

import sys

import numpy as np
import torch
from iteration_audit import read
from mechanism_audit import evaluate
from utility_train import ARCHS, OUT, ROOT, SEEDS, model, verify

from reasonforge.core import digest
from reasonforge.discovery.search import edits
from reasonforge.integration import utility as u
from reasonforge.memory import atomic


def check_seal(stage):
    data = read(OUT / "selector.json")
    verify(data["sources"])
    verify(data["artifacts"])
    if stage == "transfer":
        seal = read(OUT / "transfer.json")
        assert digest((OUT / "selector.json").read_bytes()) == seal["selector"]
        verify(seal["artifacts"])
    return data


def independent_truth(ids):
    return np.array([int(any((int(i) >> k) & 3 == 3 for k in (0, 2, 4))) for i in ids])


def check_pool(net, file, log, perm, centers, allowed):
    # Traverse all original-coordinate radius-three masks, independently of column order.
    masks = edits(16, 3)
    count = 0
    events = log["events"]
    assert len(events) <= 192 and all(r[0] in centers for r in events)
    for anchor in centers:
        ids = anchor ^ masks
        legal = np.isin(ids % 1024, allowed)
        ids = ids[legal]
        count += len(ids)
        pred = evaluate(net, u.inputs(ids, perm), file)
        truth = independent_truth(ids)
        assert pred[0] == truth[0]
        flipped = ids[pred != pred[0]] ^ anchor
        minimal = {int(m) for m in flipped if ((flipped & m) == flipped).sum() == 1}
        batch = [r for r in events if r[0] == anchor]
        assert len(batch) == min(len(flipped), 8) == len({v[1] for v in batch})
        remaining = [len(flipped) - len(minimal), len(minimal)]
        for _, target, small, valid in batch:
            m = anchor ^ target
            assert m in flipped and (m in minimal) == small
            assert valid == (m & 1023 == 0)
            if valid:
                assert independent_truth([target])[0] == truth[0]
        schedule: list[int] = []
        while len(schedule) < len(batch):
            for kind in [1, 0]:
                if remaining[kind] and len(schedule) < len(batch):
                    schedule.append(bool(kind))
                    remaining[kind] -= 1
        assert schedule == [r[2] for r in batch]
    assert log["queries"] == count


def check(stage):
    data = check_seal(stage)
    sets = [set(s.tolist()) for phase in SEEDS for s in u.partition(phase)]
    assert len(set.union(*sets)) == sum(map(len, sets)) == 1024
    train, repair, test = u.partition(stage)
    blocks = []
    candidates = 0
    for seed in SEEDS[stage]:
        out = ROOT / stage / str(seed)
        d = read(out / "done.json")
        a = np.load(out / "inputs.npz")
        perm, draws, centers = a["perm"], a["draws"], a["centers"]
        assert (
            np.isin(draws % 1024, train).all() and np.isin(centers % 1024, repair).all()
        )
        assert len(set(centers % 1024)) == len(centers) <= 24
        for depth, arch in enumerate(ARCHS):
            path = out / arch
            net = model(arch, seed)
            log = d["logs"][arch]
            file = path / "parent.pt"
            check_pool(net, file, log, perm, centers, np.r_[train, repair])
            pool = u.pool(log["events"])
            candidates += len(pool)
            x = u.features(net, perm, draws, pool, depth)
            assert np.allclose(x, np.array(log["features"]).reshape(x.shape))
            jobs = log["jobs"]
            for job in jobs:
                assert len(job["curve"]) == 40 and np.isfinite(job["curve"]).all()
                assert digest((path / (job["name"] + ".pt")).read_bytes()) == job["sha"]
            if stage == "development":
                ids = u.expand(test)
                truth = independent_truth(ids)
                flags = np.stack(
                    [
                        np.array([int(i >> k & 7).bit_count() >= 2 for i in ids])
                        != truth
                        for k in (10, 13)
                    ]
                )
                n = flags.sum(0)
                w = np.choose(
                    n, [0.8 * 0.45**2 + 0.2, 0.8 * 0.55 * 0.45, 0.8 * 0.55**2]
                )
                values = []
                for job in jobs:
                    pred = evaluate(
                        net, u.inputs(ids, perm), path / (job["name"] + ".pt")
                    )
                    value = w @ (pred == truth) / w.sum()
                    assert abs(value - job["score"]) < 1e-12
                    values.append(value)
                if len(pool):
                    blocks.append(
                        (u.center(x), u.center(np.array(values[1:]) - values[0]))
                    )
            else:
                assert all("score" not in j for j in jobs)
                plan = read(path / "selection.json")
                assert plan["candidates"] == pool.tolist() and plan["parent"] == digest(
                    file.read_bytes()
                )
                scores = u.center(x) @ np.array(data["coef"])
                assert np.allclose(scores, plan["scores"])
                chosen = plan["choices"]
                assert {r["name"] for r in jobs} == set(chosen)
                assert (
                    chosen["all"] == list(range(len(pool))) and not chosen["continued"]
                )
                tie = np.random.default_rng(seed + 902).random(len(pool))
                keys: dict[str, list[tuple]] = {
                    "minimal": [
                        (-int(m), int(a ^ b).bit_count(), float(tie[i]))
                        for i, (a, b, m) in enumerate(pool)
                    ],
                    "learned": [
                        (-float(v), float(tie[i])) for i, v in enumerate(scores)
                    ],
                    "random": [(float(v),) for v in tie],
                }
                for method, order_keys in keys.items():
                    assert (
                        chosen[method]
                        == sorted(range(len(pool)), key=order_keys.__getitem__)[:8]
                    )
    if stage == "development":
        # Independent ridge solution by least squares with appended identity penalty.
        dim = len(u.FEATURES)
        sd = np.sqrt(np.mean([np.mean(v * v, 0) for v, _ in blocks], 0))
        sd[sd < 1e-10] = 1
        design = np.vstack(
            [x / sd / np.sqrt(len(x)) for x, _ in blocks] + [np.eye(dim)]
        )
        y = np.concatenate([v / np.sqrt(len(v)) for _, v in blocks] + [np.zeros(dim)])
        beta = np.linalg.lstsq(design, y, rcond=None)[0] / sd
        assert np.allclose(beta, data["coef"], atol=1e-9)
    atomic(
        OUT / (stage + "_audit.json"),
        {
            "stage": stage,
            "verified_parents": 2 * len(SEEDS[stage]),
            "examples": candidates,
            "seal": digest(
                (
                    OUT
                    / ("selector.json" if stage == "development" else "transfer.json")
                ).read_bytes()
            ),
        },
    )
    print(stage, candidates)


if __name__ == "__main__":
    torch.set_num_threads(1)
    check(sys.argv[1])
