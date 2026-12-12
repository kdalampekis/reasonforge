import time
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case
from scientist import campaign, read

from reasonforge.core import bits, digest
from reasonforge.discovery.scientist import Bridge
from reasonforge.discovery.search import edits, order
from reasonforge.integration.local import LocalModel
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import network, quantize


def acquire(seed, tool, filtered):
    root = Path(f"artifacts/acquire_v4/majority_{seed}")
    a = np.load(root / "inputs.npz")
    x = bits(14)[:, a["perm"]]
    parent = network(14, seed)
    assert (
        digest((root / "parent.pt").read_bytes()) == read(root / "done.json")["parent"]
    )
    parent.load_state_dict(torch.load(root / "parent.pt", weights_only=True))
    z = exact(x, quantize(parent))
    centers = a["centers"][:16]
    ball = a["ball"][:16]
    masks = edits(14, 3)
    if tool == "probability":
        counts = np.bincount(a["train"], minlength=len(x))
        # Product Bernoulli estimate in log space.
        p = (counts @ x + 1) / (len(a["train"]) + 2)
        mass = x @ np.log(p) + (1 - x) @ np.log(1 - p)
        ranks = [
            np.lexsort((-mass[b], z[b].argmax(1) == z[c].argmax()))
            for c, b in zip(centers, ball)
        ]
    else:
        ranks, _ = order(tool, masks, z[ball], 14, seed)
    events = []
    for c, b, rank in zip(centers, ball, ranks):
        j = next(
            int(b[k]) for k in rank if k and (not filtered or b[k] % 256 == c % 256)
        )
        y = int(c & 3 == 3 or c & 12 == 12)
        valid = bool(j % 256 == c % 256)
        assert z[c].argmax() == y
        events.append([int(c), j, valid, bool(valid and z[j].argmax() != y)])
    return events


def episode(cfg, base, policy, seed, out, history):
    start = time.perf_counter()
    settings = {**base, **cfg, "enabled": cfg["policies"]}
    bridge = None
    if policy in ("single", "team", "memory"):
        client = LocalModel(cfg, out, seed)
        bridge = Bridge(policy, {role: client for role in cfg["roles"]}, settings)
    rng = np.random.default_rng(seed + 22)

    def ask(role, prompt, choices, data, preferred):
        if bridge:
            return bridge.ask(role, prompt, choices, data, history).action
        if policy == "fixed":
            return choices[0]
        return preferred if policy == "heuristic" else str(rng.choice(choices))

    tool = ask(
        "xai",
        "Choose one search method for unknown failure discovery on correct predictions. Formal means minimal flip, failure means strongest opposing margin, hybrid breaks formal ties by occlusion.",
        [
            "random",
            "formal",
            "failure",
            "hybrid",
            "occlusion",
            "probability",
            "uncertainty",
        ],
        {"radius": 3, "attempts": 16},
        "failure",
    )
    semantic = ask(
        "domain",
        "Choose whether to use a free same-source validity check before submitting 16 proposals. Only valid errors count.",
        ["blind", "filter"],
        {"search": tool},
        "filter",
    )
    examples = acquire(seed, tool, semantic == "filter")
    c = load_case(53)
    ids = [303, 1525]
    h = exact(c.d.X[ids], quantize(c.parent)[:2]).clip(min=0)
    same = bool(np.array_equal(*h))
    different = bool(c.d.y[ids[0]] != c.d.y[ids[1]])
    assert same and different
    choice = ask(
        "verifier",
        "Can any deterministic head using only these features predict both required labels?",
        ["yes", "no"],
        {"identical_features": same, "different_required_labels": different},
        "no",
    )
    initial = {
        "tool": tool,
        "semantic": semantic,
        "examples": examples,
        "collision": choice,
        "hits": sum(e[-1] for e in examples),
    }
    atomic(out / "preliminary.json", initial)
    result = campaign(seed, policy, out / "lab", settings, bridge, history)
    return {**initial, **result, "elapsed": time.perf_counter() - start}


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read("configs/local_science.json")
    base = read(cfg["base"])
    root = Path("artifacts/local_v5")
    with lock(root):
        for policy in cfg["policies"]:
            history: list[dict] = []
            for seed in cfg["seeds"]:
                out = root / policy / str(seed)
                if (out / "record.json").exists():
                    row = read(out / "record.json")
                    if row["config"] != digest([cfg, base]):
                        raise ValueError("config drift")
                else:
                    out.mkdir(parents=True)
                    try:
                        row = episode(cfg, base, policy, seed, out, history)
                    except Exception as exc:  # noqa: BLE001 - preserve failed episodes without retries
                        row = {
                            "policy": policy,
                            "seed": seed,
                            "error": str(exc),
                            "kind": type(exc).__name__,
                        }
                    row["config"] = digest([cfg, base])
                    atomic(out / "record.json", row)
                print(
                    policy,
                    seed,
                    row.get("hits"),
                    row.get("ranking", {}).get("selected"),
                    row.get("error"),
                    flush=True,
                )
                if "error" not in row:
                    history.append(
                        {
                            "method": row["tool"],
                            "semantic": row["semantic"],
                            "hits": row["hits"],
                            "accepted": row["ranking"]["selected"],
                        }
                    )


if __name__ == "__main__":
    main()
