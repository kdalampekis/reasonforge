import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case
from torch.nn import functional as F

from reasonforge.core import digest
from reasonforge.integration.envelope import bounds, robust_reason
from reasonforge.integration.geometry import extensions, information, near
from reasonforge.memory import atomic, lock
from reasonforge.probability import circuits as pc
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize


def study(seed, out, ids):
    tick = time.perf_counter()
    c = load_case(seed)
    d = c.d
    X = d.X
    n = len(X)
    r = c.target
    good = d.y == r.label
    e = r.mask(d)
    codes = d.codes
    A = codes == 7 * d.y
    B = codes == 7 * (1 - d.y)
    weights = np.stack(
        (np.ones(n, int), 1 + 20 * A, 1 + 20 * B, A.astype(int), B.astype(int))
    )
    values, lo, hi = bounds(weights, e, good)
    audit: list[dict] = []
    for w in weights:
        model = pc.learn_psdd(pc.compile_sdd(w > 0), w)
        evidence = {i: int(X[r.sample, i]) for i in r.fixed}
        mass = pc.reason_coverage(model, evidence)
        sub = pc.restrict(model, good)
        actual = pc.reason_coverage(sub[0], evidence) * sub[1] / mass if mass else None
        assert actual == values[len(audit)]
        bad = e & ~good & (d.split == "repair")
        result = pc.probabilistic_counterexample(model, bad, {})
        if result:
            assert bad[result[0]] and w[result[0]] == w[bad].max()
        audit.append(
            {
                "coverage": str(mass),
                "reliability": str(actual) if actual is not None else None,
                "witness": result[0] if result else None,
            }
        )
    train = c.train
    freq = (X[train].sum(0) + 1) / (len(train) + 2)
    product = np.prod(np.where(X, freq, 1 - freq), 1)
    empirical = float(good[train][e[train]].mean()) if e[train].any() else None
    estimates = {
        "empirical": empirical,
        "product": float(product[e & good].sum() / product[e].sum()),
        "empirical_count": int(e[train].sum()),
    }
    robust = robust_reason(weights, c.old, d.y, int(c.anchors[0]))
    sensitivity = []
    for k in (0, 1, 5, 20, 100):
        p = 1 + k * A
        sensitivity.append(float(p[e & good].sum() / p[e].sum()))
    layers = []
    for k in (0, 1, 2):
        h = exact(X, quantize(c.parent)[:k]).clip(min=0)
        req = {i: int(d.y[i]) for i in ids}
        trials = extensions(h, d.source, req, X[:, :8])
        full = extensions(h, d.source, {i: int(d.y[i]) for i in range(n)}, X[:, :8])
        layers.append(
            {
                "info": information(h, d.y, X[:, 8]),
                "near": near(h / 256**k, d.y),
                "balanced": trials,
                "full": full,
            }
        )
    repair = np.flatnonzero(d.split == "repair")
    W = torch.tensor(weights[:, repair], dtype=torch.float32)
    W /= W.sum(1, keepdim=True)
    dev = d.split == "dev"
    rows = []
    for arm in ("continued", "uniform", "aligned", "robust", "sparse", "retrain"):
        net = network(12, seed) if arm == "retrain" else copy.deepcopy(c.parent)
        opt = torch.optim.Adam(net.parameters(), lr=0.001)
        rng = np.random.default_rng(seed)
        curve = []
        for _ in range(60):
            idx = rng.choice(train, 128)
            task = F.cross_entropy(net(c.X[idx]), c.Y[idx])
            loss = W @ F.cross_entropy(net(c.X[repair]), c.Y[repair], reduction="none")
            term = (
                loss[0]
                if arm == "uniform"
                else loss[1]
                if arm == "aligned"
                else loss.max()
            )
            total = task + (0 if arm == "continued" else 1) * term
            opt.zero_grad()
            total.backward()
            if arm == "sparse":
                for i, layer in enumerate((net[0], net[2], net[4])):
                    layer.bias.grad.zero_()
                    if i == 0:
                        layer.weight.grad.zero_()
                    else:
                        layer.weight.grad[:, 1:] = 0
            opt.step()
            curve.append(total.item())
        path = out / f"{arm}.pt"
        checkpoint(net, path)
        p = exact(X, quantize(net)).argmax(1)
        accuracy = (weights[:, dev] @ (p[dev] == d.y[dev])) / weights[:, dev].sum(1)
        rows.append(
            {
                "method": arm,
                "accuracy": accuracy.tolist(),
                "worst": float(accuracy.min()),
                "kept": sum(rule.holds(d, p) for rule in c.rules),
                "lost": int((p[c.anchors] != c.old[c.anchors]).sum()),
                "curve": curve,
                "sha": digest(path.read_bytes()),
            }
        )
    return {
        "seed": seed,
        "rows": rows,
        "audit": audit,
        "robust": robust,
        "low": str(lo),
        "high": str(hi),
        "sensitivity": sensitivity,
        "estimates": estimates,
        "layers": layers,
        "seconds": time.perf_counter() - tick,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/env_v5")
    with lock(root):
        for case in json.loads(Path("results/next/balanced.json").read_text()):
            out = root / str(case["seed"])
            if (out / "done.json").exists():
                continue
            out.mkdir(exist_ok=True)
            r = study(case["seed"], out, case["balanced"]["required"])
            atomic(out / "done.json", r)
            print(case["seed"], r["low"], r["high"], flush=True)
