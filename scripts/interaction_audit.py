"""Read-only evaluation of fixed A branches, independent of fitting."""

import time
from pathlib import Path

import iteration_audit
import numpy as np
import torch
from interaction_fit import PIN_PLAN, PRE
from interaction_plan import DEV, OUT, PLAN, STORE, build, verify_dev
from iteration_audit import read, save
from mechanism_audit import evaluate
from utility_train import ARCHS, model, verify
from utility_verify import independent_truth

from reasonforge.core import digest
from reasonforge.integration import utility as u
from reasonforge.memory import atomic
from reasonforge.solver import exact
from reasonforge.training import quantize

DEN = 112 * 16 * 500
PP = 100 / DEN


def scores(net, perm, path):
    ids = u.expand(u.partition("development")[2])
    x = u.inputs(ids, perm)
    y = independent_truth(ids)
    pred = evaluate(net, x, path)
    assert np.array_equal(pred, exact(x, quantize(net)).argmax(1))
    ok = pred == y
    err = u.disagreement(ids).sum(1)
    adverse = int(ok @ np.choose(err, [81, 99, 121]))
    aligned = int(np.count_nonzero(ok & (err == 0)))
    num = adverse + 100 * aligned
    flags = np.stack(
        [
            np.array([int(i >> k & 7).bit_count() >= 2 for i in ids]) != y
            for k in (10, 13)
        ]
    )
    weight = np.prod(np.where(flags, 11, 9), axis=0) + 100 * (~flags.any(0))
    assert (weight.reshape(112, 64).sum(1) == 8000).all()
    assert num == int(weight @ ok) and (weight.sum() == DEN)
    return {
        "units": num,
        "accuracy": num * PP,
        "adverse": 100 * adverse / (112 * 16 * 400),
        "aligned": 100 * aligned / (112 * 16),
    }


def audit_vectors(folder, projected):
    with np.load(folder / "directions.npz") as data:
        g, h, raw, alt = data["vectors"].transpose(1, 0, 2)
    trace = read(folder / "trace.json")["projection"]
    assert len(trace) == len(g) == 40
    dot = (g * h).sum(1)
    active = (dot < 0) & ((g * g).sum(1) > 0) & ((h * h).sum(1) > 0)
    changed = raw.copy()
    for v in (g, h):
        changed[active] -= v[active] * (dot[active] / (v[active] ** 2).sum(1))[:, None]
    nr = np.linalg.norm(raw, axis=1)
    nc = np.linalg.norm(changed, axis=1)
    zero = (nr == 0) | (nc == 0)
    changed[zero] = raw[zero]
    changed[~zero] *= (nr[~zero] / nc[~zero])[:, None]
    assert np.allclose(alt, changed, atol=1e-10, rtol=1e-10)
    assert np.allclose(nr, np.linalg.norm(alt, axis=1))
    assert np.array_equal(active & ~zero & projected, [t["active"] for t in trace])
    assert np.array_equal(zero, [t["zero"] for t in trace])
    return trace


def main():
    start = time.monotonic()
    assert digest(PLAN.read_bytes()) == PIN_PLAN
    assert (
        digest(Path(__file__).with_name("interaction_fit.py").read_bytes())
        == read(PRE)["fit_code"]
    )
    plan = read(PLAN)
    assert plan == build()
    selector = verify_dev()
    fits = read(OUT / "fits.json")
    verify(fits["files"])
    assert len(fits["jobs"]) == plan["repairs"] == 216
    values = []
    pairs = []
    steps: list[dict] = []
    for p in plan["parents"]:
        seed = p["seed"]
        arch = ARCHS[p["depth"]]
        key = {"seed": seed, "arch": arch}
        base = DEV / str(seed)
        net = model(arch, seed)
        with np.load(base / "inputs.npz") as data:
            perm = data["perm"]
        log = read(base / "done.json")["logs"][arch]
        net.load_state_dict(torch.load(base / arch / "parent.pt", weights_only=True))
        features = u.features(
            net, perm, u.design("development", seed)[1], np.array(p["pool"]), p["depth"]
        )
        assert np.allclose(features, log["features"])
        pred = u.center(features) @ selector["coef"]
        old = {j["name"]: j["score"] for j in log["jobs"]}
        x, y = p["A1"][:2]
        r, n, mate = p["A2"][:3]
        reused = {
            "empty": "continued",
            **{k: f"single_{v}" for k, v in zip("xyrn", [x, y, r, n], strict=True)},
        }
        nums = {}
        for name in [*reused, *p["jobs"]]:
            folder = STORE / str(seed) / arch / name
            if name in reused:
                file = base / arch / (reused[name] + ".pt")
            else:
                file = folder / "child.pt"
                assert read(folder / "selected.json") == p["jobs"][name]
                curve = read(folder / "trace.json")["curve"]
                assert len(curve) == 40 and np.isfinite(curve).all()
            outcome = scores(net, perm, file)
            if name in reused:
                assert abs(old[reused[name]] * 100 - outcome["accuracy"]) < 1e-10
            nums[name] = outcome["units"]
            values.append(
                {
                    **key,
                    "name": name,
                    **outcome,
                    "utility": (nums[name] - nums["empty"]) * PP,
                    "sha": digest(file.read_bytes()),
                }
            )
            if "_" in name:
                trace = audit_vectors(folder, name.endswith("projected"))
                steps.extend({**key, "name": name, **t} for t in trace)
                if name.endswith("standard"):
                    i = r if name.startswith("repeat") else n
                    pairs.append(
                        {
                            **key,
                            "name": name,
                            "candidate": i,
                            "mate": mate,
                            "cosine": trace[0]["cos"],
                            "wrong_margin": features[i, 4],
                            "anchor_margin": features[i, 5],
                            "predicted_pp": pred[i] * 100,
                            "singleton_pp": (
                                nums["r" if i == r else "n"] - nums["empty"]
                            )
                            * PP,
                            "sources": len({p["pool"][j][0] for j in p["jobs"][name]}),
                        }
                    )
    iteration_audit.OUT = OUT
    save("scores", values)
    save("pairs", pairs)
    save("steps", steps)
    print(
        "scored",
        len(values),
        "audited steps",
        len(steps),
        "seconds",
        time.monotonic() - start,
    )
    atomic(
        OUT / "audit.json",
        {
            f: digest((OUT / f).read_bytes())
            for f in [
                "plan.json",
                "preflight.json",
                "fits.json",
                "scores.csv",
                "pairs.csv",
                "steps.csv",
            ]
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
