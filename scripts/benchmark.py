import json
import time
from pathlib import Path

import numpy as np
import torch
from check_hulls import check
from geometry_study import load_case

from reasonforge.core import Table, digest
from reasonforge.explain import families, greedy
from reasonforge.lab.operators import Budget, run
from reasonforge.memory import atomic, lock
from reasonforge.p3.domain import Reason, failures
from reasonforge.regions.bench import Mock, Task, choose, frontier
from reasonforge.regions.repair import train
from reasonforge.solver import encode, exact, query
from reasonforge.training import checkpoint, quantize


def read(p):
    return json.loads(Path(p).read_text())


def constant():
    c = load_case(53)
    a = read("artifacts/geometry_v2/53/analysis.json")["solver"]
    w = quantize(c.parent)
    step = a["rounds"][-1]["step"]
    w[-1][0][1] += step[:-1]
    w[-1][1][1] += step[-1]
    p = exact(c.d.X, w).argmax(1)
    assert np.all(p == 0) and np.array_equal(p[a["required"]], c.d.y[a["required"]])
    return np.bincount(p, minlength=2).tolist()


def prepare(seed):
    c = load_case(seed)
    j = c.target.sample
    t = Table(c.d.X, c.old)
    fam = families(t, j)
    assert fam["complete"]
    rs = [greedy(t, j), min(fam["minimal"], key=len), greedy(t, int(c.flips[0]))]
    pools = [
        failures(c.d, c.old, [Reason(int(i), s, int(c.old[i]))])
        for i, s in zip((j, j, c.flips[0]), rs)
    ]
    e1 = [(len(s), len(pool)) for s, pool in zip(rs, pools)]
    candidates = c.pools["multi"]
    rng = np.random.default_rng(seed)
    e2 = []
    for ids in (
        candidates[:16],
        rng.permutation(candidates)[:16],
        candidates[np.unique(c.d.source[candidates], return_index=True)[1][:16]],
    ):
        assert np.all(c.old[ids] != c.d.y[ids]) and np.all(c.d.split[ids] == "repair")
        e2.append((len(ids), len(np.unique(c.d.source[ids]))))
    result = query(
        c.d.X[j],
        rs[0],
        int(c.old[j]),
        lambda x: encode(x, quantize(c.parent)),
        lambda x: None,
        ms=0,
    )
    assert result.status == "UNKNOWN"
    return c, e1, e2, result.model_dump()


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/benchmark_v3")
    summary = []
    previous: list[dict] = []
    counts = constant()
    with lock(root):
        for item, proof in zip(
            read("results/next/balanced.json"),
            read("results/regions/hull.json"),
            strict=True,
        ):
            check(item, proof)
            seed = item["seed"]
            c, e1, e2, unknown = prepare(seed)
            data = read(f"artifacts/boolean_v3/{seed}/done.json")
            scores = {r["method"]: r for r in data["rows"]}
            methods = ("staged", "relation", "teacher")
            hybrids = ("contrast", "cegis", "hybrid")
            pts = [(scores[a]["delta"], scores[a]["drift"]) for a in methods]
            for policy in ("fixed", "generalist", "team", "memory"):
                tick = time.perf_counter()
                provider = Mock(policy)
                log: dict = {}

                def ask(
                    name,
                    role,
                    choices,
                    evidence,
                    correct,
                    policy=policy,
                    provider=provider,
                    log=log,
                ):
                    history = (
                        tuple(
                            (
                                m,
                                float(
                                    np.mean(
                                        [
                                            s[m]["delta"] - 0.001 * s[m]["lost"]
                                            for s in previous
                                        ]
                                    )
                                ),
                            )
                            for m in choices
                        )
                        if previous and policy == "memory" and name in ("AG3", "AG9")
                        else ()
                    )
                    task = Task(
                        name=name,
                        role=role if provider.special else "generalist",
                        choices=choices,
                        evidence=evidence,
                        history=history,
                    )
                    a = choose(provider, task)
                    log[name] = {
                        "task": task.model_dump(),
                        "action": a,
                        "score": int(a in correct),
                    }
                    return a

                alg = ("greedy", "complete", "alternate")
                ask(
                    "AG1",
                    "xai",
                    alg,
                    e1,
                    [
                        a
                        for a, v in zip(alg, e1)
                        if (v[0], -v[1]) == min((x, -y) for x, y in e1)
                    ],
                )
                strategies = ("first", "uniform", "diverse")
                ask(
                    "AG2",
                    "counterexample",
                    strategies,
                    e2,
                    [
                        a
                        for a, v in zip(strategies, e2)
                        if v[1] == max(x[1] for x in e2)
                    ],
                )
                ask(
                    "AG3",
                    "neural",
                    methods,
                    [],
                    [
                        m
                        for m in methods
                        if scores[m]["delta"] > 0 and scores[m]["lost"] == 0
                    ],
                )
                ask(
                    "AG4",
                    "verifier",
                    ("abstain", "retry"),
                    [(int(unknown["status"] == "UNKNOWN"),)],
                    ["abstain"],
                )
                loss = scores["refit"]["lost"]
                ask(
                    "AG5",
                    "evaluator",
                    ("no loss", "anchor loss"),
                    [(loss,)],
                    ["anchor loss" if loss else "no loss"],
                )
                ask(
                    "AG6",
                    "verifier",
                    ("raise cap", "change features"),
                    [(int(proof["status"] == "INFEASIBLE"),)],
                    ["change features"],
                )
                ask("AG7", "domain", ("accept", "reject"), [counts], ["reject"])
                ask("AG8", "pi", methods, pts, [methods[i] for i in frontier(pts)])
                method = ask(
                    "AG9",
                    "neural",
                    hybrids,
                    [],
                    [
                        m
                        for m in hybrids
                        if scores[m]["delta"] > 0
                        and scores[m]["kept"] == scores[m]["rules"]
                    ],
                )
                model, trace = train(c, method, item["balanced"]["required"])
                path = root / f"{policy}_{seed}.pt"
                checkpoint(model, path)
                p = exact(c.d.X, quantize(model)).argmax(1)
                assert np.array_equal(
                    p, np.load(f"artifacts/boolean_v3/{seed}/{method}.npz")["pred"]
                )
                log["AG9"].update(sha=digest(path.read_bytes()), trace=trace)
                ranking = run(root / policy, Budget(seed=seed, jobs=3), provider)
                log["AG10"] = {
                    "score": int(any(v.accepted for v in ranking.evaluated)),
                    "ranking": ranking.model_dump(),
                }
                summary.append(
                    {
                        "policy": policy,
                        "seed": seed,
                        "unknown": unknown,
                        "tasks": log,
                        "seconds": time.perf_counter() - tick,
                    }
                )
                print(seed, policy, sum(x["score"] for x in log.values()), flush=True)
            previous.append(scores)
        atomic(Path("results/regions/benchmark.json"), summary)


if __name__ == "__main__":
    main()
