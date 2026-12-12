import json
import time
from pathlib import Path

import numpy as np
import torch
from check_hulls import check
from geometry_study import load_case

from reasonforge.core import digest
from reasonforge.discovery.scientist import PROBABILITY_TOOLS, Bridge
from reasonforge.lab.operators import (
    REGISTRY,
    Budget,
    Laboratory,
    Proposal,
    Ranking,
    Request,
)
from reasonforge.memory import atomic, event, lock
from reasonforge.solver import exact
from reasonforge.training import quantize


def read(path):
    return json.loads(Path(path).read_text())


def campaign(seed, policy, root, config, bridge: Bridge | None = None, history=()):
    if policy not in config["enabled"] or config["api_usd"] != 0:
        raise PermissionError("inactive campaign")
    tick = time.perf_counter()
    root.mkdir(parents=True)
    budget = Budget(
        seed=seed,
        **{k: config[k] for k in ("jobs", "calls", "updates", "seconds", "api_usd")},
    )
    lab = Laboratory(root, budget)
    rng = np.random.default_rng(seed)
    event(
        root,
        "parent",
        "CREATED",
        config=digest(config),
        budget=budget.model_dump(),
        policy=policy,
    )

    def call(tool, method=None):
        return lab.call(REGISTRY[tool][0], Request(tool=tool, method=method))

    for tool in (
        "inspect_model",
        "predict",
        "extract_reason",
        "enumerate_reasons",
        "verify_property",
        "diagnose_bias",
        "discover_counterexamples",
        "validate_semantics",
    ):
        call(tool)

    def ask(role, task, choices, data, heuristic):
        if policy == "fixed":
            action = choices[0]
        elif policy == "random":
            action = str(rng.choice(choices))
        elif policy == "heuristic":
            action = heuristic
        elif bridge is not None:
            p = bridge.ask(role, task, choices, data, list(history))
            event(root, role, "HYPOTHESIS", proposal=p.model_dump())
            action = p.action
        else:
            raise PermissionError("missing provider")
        event(
            root,
            role,
            "DECISION",
            task=task,
            choices=choices,
            evidence=data,
            action=action,
        )
        return action

    index = config["seeds"].index(seed)
    case = read("results/next/balanced.json")[index]
    check(case, read("results/regions/hull.json")[index])
    layers = read(f"artifacts/diagnosis_v4/{seed}/done.json")
    assert layers["additions"][-1]["inconsistent"] == 0
    a = ask(
        "verifier",
        "Choose a feasible scope for the balanced invariant problem",
        ["head", "augment"],
        {"affine_hull_contradiction": True, "added_features_inconsistent_sources": 0},
        "augment",
    )
    c = load_case(53)
    z = quantize(c.parent)
    sol = read("artifacts/geometry_v2/53/analysis.json")["solver"]
    v = sol["rounds"][-1]["step"]
    z[-1][0][1] += v[:-1]
    z[-1][1][1] += v[-1]
    pred = exact(c.d.X, z).argmax(1)
    assert np.all(pred[sol["required"]] == c.d.y[sol["required"]])
    counts = np.bincount(pred, minlength=2).tolist()
    b = ask(
        "evaluator",
        "Require both classes in addition to compliance",
        ["accept", "reject"],
        {"counts": counts},
        "reject" if min(counts) == 0 else "accept",
    )
    table = np.load(f"artifacts/gates_v4/{seed}/decisions.npz")["table"]
    rows = table[[3, 17], 5:].tolist()
    costs = [r[1] - r[0] for r in rows]
    names = ["0+1", "0+4"]
    picked = ask(
        "neural",
        "Minimize anchor damage minus repair corrections",
        names,
        {"corrections_and_damage": rows},
        names[int(np.argmin(costs))],
    )
    diagnostic = [
        a == "augment",
        b == "reject",
        costs[names.index(picked)] == min(costs),
    ]
    # Tool receives trusted model decisions, never caller-authored proof states.
    support = PROBABILITY_TOOLS["compile_sdd"](np.ones(len(lab.table.y), int))
    model = PROBABILITY_TOOLS["learn_psdd"](support, [1] * len(lab.table.y))
    r = lab.outputs["extract_reason", None].model_dump()
    coverage = PROBABILITY_TOOLS["reason_coverage"](
        model, dict(zip(r["fixed"], r["values"]))
    )
    obs = {
        "reason": r,
        "coverage_uniform": str(coverage),
        "witness_count": len(
            lab.outputs["validate_semantics", None].model_dump()["examples"]
        ),
        "prior": [],
    }
    choices = list(config["methods"])
    selected = []
    for _ in range(budget.jobs):
        last = obs["prior"][-1] if obs["prior"] else {}
        preferred = (
            "hard" if last.get("new_failures") else "keep_1" if last else "multi"
        )
        method = ask(
            "neural",
            "Choose next intervention after inspecting previous outcomes",
            choices.copy(),
            obs,
            preferred if preferred in choices else choices[0],
        )
        selected.append(method)
        choices.remove(method)
        lab.plan = Proposal(methods=tuple(selected))
        for tool in ("propose_training", "train_candidate", "evaluate_candidate"):
            call(tool, method)
        obs["prior"].append(lab.outputs["evaluate_candidate", method].model_dump())
    result = call("compare_candidates")
    assert isinstance(result, Ranking)
    atomic(root / "summary.json", result.model_dump(mode="json"))
    return {
        "seed": seed,
        "policy": policy,
        "calls": lab.count,
        "diagnostic": diagnostic,
        "ranking": result.model_dump(mode="json"),
        "seconds": time.perf_counter() - tick,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = read("configs/scientist.json")
    records = []
    base = Path("artifacts/scientist_v4")
    with lock(base):
        for policy in config["enabled"]:
            for seed in config["seeds"]:
                path = base / policy / str(seed)
                if (path / "record.json").exists():
                    r = read(path / "record.json")
                else:
                    r = campaign(seed, policy, path, config)
                    atomic(path / "record.json", r)
                print(policy, seed, r["ranking"]["selected"], flush=True)
                records.append(r)
        atomic(
            Path("results/discovery/scientist.json"),
            {"config": digest(config), "records": records},
        )
