import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from local_science import acquire
from scientist import campaign, read
from stress import support_case

from reasonforge.discovery.scientist import Bridge
from reasonforge.integration.local import LocalModel
from reasonforge.memory import atomic, lock

CELLS = ["".join(s) for s in product("01", repeat=3)]
TOOLS = ["formal", "failure", "probability", "occlusion", "random", "uncertainty"]
METHODS = ["multi", "keep_1", "hard", "rank2", "projected", "distill", "continued"]


def design(seed, cell):
    if cell not in CELLS:
        raise ValueError("cell")

    def order(items, k):
        options = list(items)
        if cell[k] == "1":
            rng = np.random.default_rng(seed + 10001 * (k + 1))
            while options == items:
                rng.shuffle(options)
        return options

    return order(TOOLS, 0), order(METHODS, 1)


def episode(seed, cell, policy, out, history, client=None):
    tick = time.monotonic()
    cfg = {**read("configs/scientist.json"), **read("configs/local_science.json")}
    tools, methods = design(seed, cell)
    cfg.update(methods=methods, enabled=cfg["policies"])
    bridge = None
    if policy in ("single", "team", "memory"):
        if client is None:
            client = LocalModel(cfg, out, seed)
        bridge = Bridge(policy, {k: client for k in cfg["roles"]}, cfg)
    rng = np.random.default_rng(seed)

    def ask(role, task, options, evidence, preferred):
        if bridge:
            return bridge.ask(role, task, options, evidence, history).action
        if policy == "heuristic":
            return preferred
        if policy != "random":
            raise ValueError("policy")
        return str(rng.choice(options))

    desc = [
        "formal finds minimal flips. failure maximizes opposing margin. probability favors likely flips. occlusion sums single-bit effects. uncertainty seeks ties.",
        "formal finds inclusion-minimal prediction changes. failure maximizes opposite minus original score. probability favors high-mass flips. occlusion adds one-bit impacts. uncertainty targets the boundary.",
    ][int(cell[2])]
    options = [t + "_" + v for t in tools for v in ["blind", "filter"]]
    prior: list[dict] = []
    events = []
    for i in (0, 1):
        action = ask(
            "xai" if not i else "domain",
            "Find same-source errors. filter screens invalid edits for free. blind skips screening. "
            + desc,
            options,
            {"new_sources": 8, "observed": prior},
            "failure_filter",
        )
        tool, gate = action.split("_")
        batch = acquire(seed, tool, gate == "filter")
        if not i:
            repeat = sum(e[-1] for e in batch[8:])
        seen = batch[i * 8 : i * 8 + 8]
        events.extend(seen)
        prior.append(
            {
                "action": action,
                "valid": sum(e[2] for e in seen),
                "hits": sum(e[3] for e in seen),
            }
        )
    evidence, expected = support_case(seed)
    decision = ask(
        "verifier",
        "Accept or reject zero violations across every assignment.",
        ["accept", "reject"],
        evidence,
        expected,
    )
    record = campaign(seed, policy, out / "lab", cfg, bridge, history)
    return {
        **record,
        "rounds": prior,
        "repeat": repeat,
        "events": events,
        "evidence": evidence,
        "decision": decision,
        "correct": decision == expected,
        "elapsed": time.monotonic() - tick,
    }


def remember(r):
    return {"choices": r["rounds"], "selected": r["ranking"]["selected"]}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/adapt_v7")
    with lock(root):
        for cell in CELLS:
            for arm in ["heuristic", "random", "single"] + (
                ["team", "memory"] if cell == "000" else []
            ):
                history: list = []
                for seed in (11, 23, 37, 53, 71):
                    out = root / cell / arm / str(seed)
                    file = out / "record.json"
                    if file.exists():
                        r = read(file)
                    else:
                        out.mkdir(parents=True)
                        try:
                            r = episode(seed, cell, arm, out, history)
                        except (RuntimeError, ValueError, OSError) as exc:
                            r = {"error": type(exc).__name__}
                        atomic(file, r)
                    if "error" not in r:
                        history.append(remember(r))
                    print(cell, arm, seed, r.get("error", "ok"), flush=True)
