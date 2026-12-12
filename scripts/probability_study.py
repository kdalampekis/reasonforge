import json
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import torch
import z3
from geometry_study import load_case
from transfer import admissions

from reasonforge.core import digest
from reasonforge.counterexamples import oracle
from reasonforge.memory import atomic, lock
from reasonforge.p3.domain import Reason
from reasonforge.probability import circuits as pc
from reasonforge.probability.learning import (
    PairCircuit,
    repair_probabilistic_circuit,
    train_probabilistic_circuit,
)
from reasonforge.solver import encode, exact, query
from reasonforge.training import checkpoint, network, quantize


def solver_comparison(c, r):
    X = c.d.X
    w = quantize(c.parent)
    x = X[r.sample]
    sat = z3.Solver()
    v = [z3.Bool(f"b{i}") for i in range(12)]
    sat.add(*[v[i] == bool(x[i]) for i in r.fixed])
    bad = c.old != r.label
    sdd = pc.compile_sdd(bad)
    nodes = [z3.BoolVal(False), z3.BoolVal(True)]
    for i, l, h in sdd.nodes:
        nodes.append(z3.If(v[i], nodes[h], nodes[l]))
    sat.add(nodes[sdd.root])
    sat_status = str(sat.check())
    assert sat_status == "unsat"
    smt = query(
        x,
        r.fixed,
        r.label,
        lambda q: encode(q, w),
        lambda z: int(exact(z[None], w).argmax(1)[0]),
        2000,
    )
    literal = [
        (int(i not in r.fixed or x[i] == 0), int(i not in r.fixed or x[i] == 1))
        for i in range(12)
    ]
    assert pc.weighted_model_count(sdd, literal) == 0
    assert all(sdd.accepts(i) == bool(b) for i, b in enumerate(bad))
    assert smt.status in ("PROVED", "UNKNOWN")
    return {
        "sat": sat_status,
        "smt": smt.model_dump(),
        "sdd_nodes": len(sdd.nodes),
        "countermodels": 0,
    }


def prior_study(c, rules):
    d = c.d
    y = d.y
    old = c.old
    rows = []
    for name in ("uniform", "aligned", "reversed"):
        codes = d.codes
        high = codes == 7 * (y if name == "aligned" else 1 - y)
        weight = np.ones(len(y), int) if name == "uniform" else 1 + 20 * high
        model = pc.learn_psdd(pc.compile_sdd(np.ones(len(y), int)), weight.tolist())
        reasons = []
        for r in rules:
            e = {k: int(d.X[r.sample, k]) for k in r.fixed}
            region = r.mask(d)
            assert r.holds(d, old)
            coverage = pc.reason_coverage(model, e)
            assert coverage == Q(int(weight[region].sum()), int(weight.sum()))
            risk = Q(int(weight[region & (old != y)].sum()), int(weight.sum()))
            reasons.append(
                {
                    "fixed": r.fixed,
                    "sample": r.sample,
                    "label": r.label,
                    "coverage": str(coverage),
                    "truth": str(1 - risk / coverage),
                    "prediction": "1",
                    "gap": str(risk / coverage),
                    "risk": str(risk),
                }
            )
        r = rules[0]
        short = pc.probabilistic_reason(model, old, r.sample, Q(19, 20))
        mask = Reason(r.sample, tuple(short["fixed"]), r.label).mask(d)
        assert Q(
            int(weight[mask & (old == r.label)].sum()), int(weight[mask].sum())
        ) == Q(short["probability"])
        mismatch = old != y
        candidates = (
            mismatch
            & (d.split == "repair")
            & np.logical_or.reduce([s.mask(d) for s in rules])
        )
        ids = np.flatnonzero(candidates)
        witness = pc.probabilistic_counterexample(model, candidates, {})
        assert witness is not None
        j, p = witness
        assert candidates[j] and p == Q(int(weight[ids].max()), int(weight.sum()))
        solver = z3.Solver()
        idx = z3.Int("row")
        solver.add(z3.Or([idx == int(i) for i in ids]))
        assert solver.check() == z3.sat
        k = solver.model()[idx].as_long()
        random = int(np.random.default_rng(c.seed).choice(ids))
        for b in (j, k, random):
            assert candidates[b] and oracle(d.X[b]) != old[b]
        paired = np.arange(len(y)) ^ 1792
        before = pc.dependency_risk(model, old, paired)
        # Exact minimum weighted disagreement with the original decisions subject to one constant per repair fiber.
        repairs = []
        for method in ("count", "mass"):
            scores = weight if method == "mass" else np.ones_like(weight)
            pred = old.copy()
            for g in c.g[d.split[c.g[:, 0]] == "repair"]:
                pred[g] = int(scores[g] @ (2 * old[g] - 1) > 0)
            affected = d.split == "repair"
            assert np.all(pred[affected] == pred[paired[affected]])
            repairs.append(
                {
                    "method": method,
                    "risk": str(pc.dependency_risk(model, pred, paired)),
                    "drift": float(weight[pred != old].sum() / weight.sum()),
                    "error": float(weight[pred != y].sum() / weight.sum()),
                }
            )
        rows.append(
            {
                "prior": name,
                "short": short,
                "reasons": reasons,
                "rank": sorted(
                    range(len(rules)), key=lambda i: Q(reasons[i]["risk"]), reverse=True
                ),
                "witnesses": [(i, str(model.mass[i])) for i in (j, k, random)],
                "dependency": str(before),
                "repairs": repairs,
            }
        )
    return rows


def active(c, rules, probs):
    # A train-only model estimates conditional error. No ground truth in the selection score.
    d = c.d
    masks = np.stack([r.mask(d) for r in rules])
    candidate = np.flatnonzero((d.split == "repair") & masks.any(0))
    support = masks[:, candidate]
    error = 1 - probs[candidate, c.old[candidate]]
    estimated = (support * error).sum(1)
    options = {}
    for name, score in [("logical", support.sum(1)), ("risk", estimated)]:
        rank = np.argsort(-score, kind="stable")
        chosen = []
        for i in rank:
            pool = candidate[support[i]]
            if name == "risk":
                pool = pool[np.argsort(-error[support[i]])]
            unique = [int(j) for j in pool if int(j) not in chosen]
            if unique:
                chosen.append(unique[0])
            if len(chosen) == 4:
                break
        assert len(chosen) == 4
        options[name] = chosen
    options["random"] = (
        np.random.default_rng(c.seed).choice(candidate, 4, replace=False).tolist()
    )
    return options


def study(seed, out):
    tick = time.perf_counter()
    c = load_case(seed)
    hints = json.loads(
        Path(f"artifacts/strategies_v1/D0_{seed}/inputs.json").read_text()
    )
    rules = [
        Reason(r["sample"], tuple(r["fixed"]), r["label"]) for r in hints["reasons"]
    ]
    solver = solver_comparison(c, rules[0])
    priors = prior_study(c, rules)
    trials = []
    for name in ("D0", "D4"):
        if name == "D0":
            d, train, old = c.d, c.train, c.old
        else:
            d = admissions()
            parent = Path(f"artifacts/transfer_v3/admissions_{seed}")
            train = np.load(parent / "train.npy")
            mlp = network(10, seed)
            mlp.load_state_dict(torch.load(parent / "parent.pt", weights_only=True))
            old = exact(d.X, quantize(mlp)).argmax(1)
            assert np.array_equal(old, np.load(parent / "parent.npy"))
        assert np.all(d.split[train] == "train")
        y = torch.tensor(d.y)
        dev = d.split == "dev"
        metrics: list[dict] = []
        for kind in ("circuit", "hybrid"):
            x = torch.tensor(d.X if kind == "circuit" else np.column_stack((d.X, old)))
            net = PairCircuit(x.shape[1])
            curve = train_probabilistic_circuit(net, x, y, train, seed)

            def record(
                model,
                method,
                trace,
                ids,
                x=x,
                name=name,
                kind=kind,
                dev=dev,
                old=old,
                d=d,
                metrics=metrics,
            ):
                path = out / f"{name}_{kind}_{method}.pt"
                checkpoint(model, path)
                p = model(x).detach().numpy()
                assert (
                    np.isclose(np.exp(p).sum(), 1, atol=1e-5)
                    if kind == "circuit"
                    else np.isfinite(p).all()
                )
                metrics.append(
                    {
                        "kind": kind,
                        "method": method,
                        "sha": digest(path.read_bytes()),
                        "curve": trace,
                        "ids": ids,
                        "hits": int((d.y[ids] != old[ids]).sum()),
                        "accuracy": float((p.argmax(1)[dev] == d.y[dev]).mean()),
                    }
                )

            record(net, "base", curve, [])
            if name == "D0" and kind == "circuit":
                selections = active(c, rules, net(x).softmax(1).detach().numpy())
                for method, ids in selections.items():
                    assert all(
                        d.split[i] == "repair" and oracle(d.X[i]) == d.y[i] for i in ids
                    )
                    child, trace = repair_probabilistic_circuit(
                        net, x, y, train, ids, seed
                    )
                    record(child, method, trace, ids)
        # Joint constrained support includes the separate true-label node.
        joint = np.zeros(len(d.X) * 2, int)
        valid = np.arange(len(d.y)) + d.y * len(d.y)
        joint[valid] = 1
        counts = np.bincount(valid[train], minlength=len(joint))
        psdd = pc.learn_psdd(pc.compile_sdd(joint), counts.tolist(), 1)
        e = {0: 1, 1: 1}
        m = pc.compute_mpe(psdd, e)
        assert m is not None
        j, mass = m
        assert j & 3 == 3 and mass == max(psdd.mass[3::4])
        repaired = pc.repair_psdd(
            psdd, [2 if i & 3 == 3 else 1 for i in range(len(joint))]
        )
        assert all(bool(a) == bool(b) for a, b in zip(psdd.mass, repaired.mass))
        marg = pc.compute_marginals(psdd, e)
        assert marg[-1] == sum(psdd.mass[len(d.y) + 3 :: 4]) / sum(psdd.mass[3::4])
        trials.append(
            {
                "task": name,
                "neural": float((old[dev] == d.y[dev]).mean()),
                "models": metrics,
                "prior": str(pc.reason_coverage(psdd, e)),
                "posterior": str(pc.reason_coverage(repaired, e)),
                "mpe": j,
                "label": str(marg[-1]),
                "nodes": len(psdd.nodes),
            }
        )
    atomic(
        out / "done.json",
        {
            "seed": seed,
            "solver": solver,
            "priors": priors,
            "trials": trials,
            "seconds": time.perf_counter() - tick,
        },
    )
    print(
        seed,
        solver["smt"]["status"],
        [len(pr["short"]["fixed"]) for pr in priors],
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/probability_v1")
    with lock(root):
        for seed in (11, 23, 37, 53, 71):
            out = root / str(seed)
            if (out / "done.json").exists():
                continue
            out.mkdir(exist_ok=True)
            study(seed, out)
