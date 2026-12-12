import copy
import json
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case
from torch.nn import functional as F

from reasonforge.core import digest
from reasonforge.counterexamples import oracle
from reasonforge.memory import atomic, lock
from reasonforge.p3.domain import Reason
from reasonforge.probability.learning import PairCircuit, repair_probabilistic_circuit
from reasonforge.solver import exact
from reasonforge.training import checkpoint, quantize


def trial(seed, out):
    c = load_case(seed)
    d = c.d
    root = Path(f"artifacts/probability_v1/{seed}")
    net = PairCircuit(12)
    net.load_state_dict(torch.load(root / "D0_circuit_base.pt", weights_only=True))
    x = torch.tensor(d.X)
    prior = json.loads((root / "done.json").read_text())["trials"][0]["models"]
    rules = json.loads(
        Path(f"artifacts/strategies_v1/D0_{seed}/inputs.json").read_text()
    )["reasons"]
    region = np.stack(
        [Reason(r["sample"], tuple(r["fixed"]), r["label"]).mask(d) for r in rules]
    )
    pool = np.flatnonzero(region.any(0) & (d.split == "repair"))
    support = region[:, pool]
    q = 1 - net(x[pool]).softmax(1).detach().numpy()[np.arange(len(pool)), c.old[pool]]
    logits = exact(d.X[pool], quantize(c.parent))
    strategies = {
        "continued": [],
        "uncertainty": pool[
            np.argsort(abs(logits[:, 0] - logits[:, 1]), kind="stable")[:4]
        ].tolist(),
        "point_risk": pool[np.argsort(-q)[:4]].tolist(),
        "random": next(r["ids"] for r in prior if r["method"] == "random"),
    }
    for name, weighted, points in [
        ("logical", False, False),
        ("region_only", True, False),
        ("example_only", False, True),
        ("risk", True, True),
    ]:
        ids = []
        for i in np.argsort(-(support * (q if weighted else 1)).sum(1), kind="stable"):
            idx = pool[support[i]]
            if points:
                idx = idx[np.argsort(-q[support[i]])]
            unused = [int(j) for j in idx if j not in ids]
            if unused:
                ids.append(unused[0])
            if len(ids) == 4:
                break
        strategies[name] = ids
    rows = []
    dev = d.split == "dev"
    for method, ids in strategies.items():
        assert len(set(ids)) == (0 if method == "continued" else 4)
        assert all(d.split[j] == "repair" and oracle(d.X[j]) == d.y[j] for j in ids)
        child, curve = repair_probabilistic_circuit(net, x, c.Y, c.train, ids, seed)
        pred = child(x).argmax(1).numpy()
        acc = float((pred[dev] == d.y[dev]).mean())
        for previous in prior:
            if previous["method"] == method:
                assert ids == previous["ids"] and acc == previous["accuracy"]
        model = copy.deepcopy(c.parent)
        rng = np.random.default_rng(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)
        draws = np.random.default_rng(seed + 91)
        loss_trace = []
        for _ in range(40):
            batch = rng.choice(c.train, 128)
            if ids:
                batch[:32] = draws.choice(ids, 32)
            loss = F.cross_entropy(model(c.X[batch]), c.Y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_trace.append(loss.item())
        hashes = []
        for key, model_i in (("mlp", model), ("ac", child)):
            path = out / f"{method}_{key}.pt"
            checkpoint(model_i, path)
            hashes.append(digest(path.read_bytes()))
        p = exact(d.X, quantize(model)).argmax(1)
        rows.append(
            {
                "method": method,
                "ids": ids,
                "hits": int((d.y[ids] != c.old[ids]).sum()),
                "accuracy": acc,
                "mlp": float((p[dev] == d.y[dev]).mean()),
                "lost": int((c.old[c.anchors] != p[c.anchors]).sum()),
                "kept": sum(r.holds(d, p) for r in c.rules),
                "hashes": hashes,
                "curve": [curve, loss_trace],
            }
        )
    atomic(out / "done.json", {"seed": seed, "rows": rows})


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/prob_controls_v1")
    with lock(root):
        for seed in (11, 23, 37, 53, 71):
            out = root / str(seed)
            if (out / "done.json").exists():
                continue
            out.mkdir(exist_ok=True)
            trial(seed, out)
