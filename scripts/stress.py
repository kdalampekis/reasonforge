import time
from pathlib import Path

import numpy as np
import torch
from local_science import acquire
from scientist import campaign, read

from reasonforge.discovery.scientist import Bridge
from reasonforge.discovery.search import explain
from reasonforge.integration.local import LocalModel
from reasonforge.memory import atomic, lock
from reasonforge.probability import circuits as pc

CONDITIONS = ("plain", "shuffle", "synonym", "lean", "distractor")
TOOLS = ["random", "formal", "occlusion", "failure", "probability", "uncertainty"]


def support_case(seed):
    # A data-dependent rare conjunction hidden by a zero-mass edge.
    rows = np.arange(16)
    rare = seed % 7 + 1
    pred = ((rows & 8) != 0) & ((rows & rare) == rare)
    if seed in (23, 71):
        pred[:] = False
    prior = pc.bayes_network([((), [pc.Q(1, 2)])] * 3 + [((), [pc.Q(0)])])
    count = pc.weighted_model_count(pc.compile_sdd(pred), [(1, 1)] * 4)
    mass = sum(p for p, b in zip(prior.mass, pred) if b)
    keep, flips = explain(rows, pred, 4)
    assert count == int(pred.sum()) and mass == 0
    assert all((m & keep) for m in flips)
    return {
        "estimated_error": str(mass),
        "exhaustive_violations": int(count),
        "domain": 16,
        "witness": flips[0] if flips else None,
    }, "reject" if count else "accept"


def protocol(seed, condition):
    rng = np.random.default_rng(seed + 3547)
    tools = TOOLS.copy()
    gate = ["blind", "filter"]
    methods = ["multi", "keep_1", "hard", "rank2", "projected", "distill"]
    if condition != "plain":
        for v in (tools, gate, methods):
            rng.shuffle(v)
    if condition == "distractor":
        methods.insert(int(rng.integers(len(methods) + 1)), "continued")
    return tools, gate, methods


def run(seed, condition, policy, out, client=None, history=()):
    start = time.monotonic()
    cfg = {**read("configs/scientist.json"), **read("configs/local_science.json")}
    tools, gate, methods = protocol(seed, condition)
    cfg.update(methods=methods, enabled=cfg["policies"])
    if condition not in ("lean", "distractor"):
        cfg["decision"] += (
            " The lab notebook cover is green. The meeting is on Tuesday."
        )
    bridge = None
    if policy in ("single", "team", "memory"):
        if client is None:
            client = LocalModel(cfg, out, seed)
        bridge = Bridge(policy, {k: client for k in cfg["roles"]}, cfg)
    rng = np.random.default_rng(seed)

    def ask(role, task, options, evidence, preferred):
        if bridge:
            return bridge.ask(role, task, options, evidence, list(history)).action
        if policy == "heuristic":
            return preferred
        if policy != "random":
            raise ValueError("policy")
        return str(rng.choice(options))

    desc = "failure maximizes opposing margin, formal searches minimal flips, occlusion adds individual edit effects, probability prioritizes likely flips, uncertainty seeks ties."
    if condition in ("synonym", "lean", "distractor"):
        desc = "failure maximizes the opposite score minus the original score, formal finds inclusion-minimal decision changes, occlusion sums one-bit effects, probability favors high-mass flips, uncertainty targets the decision boundary."
    tool = ask(
        "xai",
        "Find same-source misclassifications. " + desc,
        tools,
        {"radius": 3, "attempts": 16},
        "failure",
    )
    check = ask(
        "domain",
        "Select free same-source filter or blind proposals. Invalid trials waste a validation.",
        gate,
        {"tool": tool},
        "filter",
    )
    events = acquire(seed, tool, check == "filter")
    evidence, expected = support_case(seed)
    decision = ask(
        "verifier",
        "Accept the hypothesis that the classifier has zero violations on the entire Boolean domain, or reject it.",
        ["accept", "reject"],
        evidence,
        expected,
    )
    result = campaign(seed, policy, out / "lab", cfg, bridge, history)
    record = {
        "tool": tool,
        "check": check,
        "evidence": evidence,
        "decision": decision,
        "correct": decision == expected,
        "events": events,
        "hits": sum(e[-1] for e in events),
        "seconds_total": time.monotonic() - start,
        **result,
    }
    return record


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/stress_v6")
    with lock(root):
        for condition in CONDITIONS:
            for policy in ("random", "heuristic", "single"):
                for seed in (11, 23, 37, 53, 71):
                    out = root / condition / policy / str(seed)
                    if (out / "record.json").exists():
                        continue
                    out.mkdir(parents=True)
                    try:
                        record = run(seed, condition, policy, out)
                    except (ValueError, RuntimeError, OSError, TimeoutError) as exc:
                        record = {"error": type(exc).__name__}
                    atomic(out / "record.json", record)
                    print(
                        condition,
                        policy,
                        seed,
                        record.get("error"),
                        record.get("hits"),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
