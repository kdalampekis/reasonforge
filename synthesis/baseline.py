"""A. Multiobjective integer solver and time-bounded general purpose MILP."""

import json
import resource
import time
import warnings

import numpy as np
import torch
from scipy.optimize import Bounds, LinearConstraint, milp

from internal.domain import SEEDS, generate, update
from synthesis.model import OLD, ROOT, bits, load, native, replay, replay_mask, save


def general(m, X, y, d):
    start = time.perf_counter()
    z, H = replay(m, X)
    w = m[-1].weight.detach().numpy()[0]
    b = m[-1].bias.item()
    n = len(w)
    err = (z > 0) != y
    signed = H * w * (2 * y[:, None] - 1)
    intercept = b * (2 * y - 1)
    lb = intercept + signed.clip(max=0).sum(1)
    # Strictly positive side has a small modeling tolerance. Actual replay controls acceptance.
    threshold = y * 1e-7
    big = np.maximum(0, threshold - lb)
    extra = np.zeros((len(y), err.sum()))
    extra[err] = -np.diag(big[err])
    lower = np.where(err, threshold - big, threshold) - intercept
    mat = np.column_stack([signed, extra])
    cost = np.r_[np.zeros(n), -np.ones(err.sum())]
    ready = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        result = milp(
            cost,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(mat, lower, np.inf),
            options={"time_limit": 1.0, "mip_rel_gap": 0.0, "threads": 1},
        )
    end = time.perf_counter()
    # Parent supplies a verified initial incumbent regardless of solver status.
    cuts = np.zeros(n, bool)
    candC = candD = -1
    if result.x is not None:
        cuts = result.x[:n] < 0.5
        with torch.no_grad():
            orig = m[-1].weight.clone()
            m[-1].weight[:, cuts] = 0
            bad = (replay(m, X)[0] > 0) != y
            m[-1].weight.copy_(orig)
        candC = int((err & ~bad).sum())
        candD = int((~err & bad).sum())
    C = candC if candD == 0 else 0
    # Independent conservative bound: each original error must be individually reachable.
    upper = int((err & (intercept + signed.clip(min=0).sum(1) >= -1e-8)).sum())
    assert upper >= C
    np.savez(
        d / "milp.npz",
        cut=cuts,
        solver=result.x if result.x is not None else [],
        y=y,
        z=z,
        h=H,
        w=w,
        b=b,
    )
    return {
        "status": result.status,
        "message": result.message,
        "nodes": result.get("mip_node_count"),
        "solverGap": result.get("mip_gap"),
        "dual": result.get("mip_dual_bound"),
        "primal": result.fun,
        "candidateC": candC,
        "candidateD": candD,
        "accepted": C,
        "errors": int(err.sum()),
        "upper": upper,
        "gap": upper - C,
        "build": ready - start,
        "seconds": end - ready,
        "check": time.perf_counter() - end,
        "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def exact(run, seed, d):
    start = time.perf_counter()
    model, X, y, A = load(seed)
    err = A[:, 0] < 0
    ready = time.perf_counter()
    _, b, m, s = run(A, err)
    end = time.perf_counter()
    # Only now inspect the exhaustive objective labels.
    with np.load(OLD / str(seed) / "frontier.npz") as ref:
        c = ref["corrected"]
        damage = ref["damaged"]
    limit = (~err).sum() + 1
    refbest = np.zeros(limit, int)
    np.maximum.at(refbest, damage, c)
    assert np.array_equal(b[:limit], np.maximum.accumulate(refbest))
    ids = np.flatnonzero(np.diff(b[:limit], prepend=-1) > 0)
    for i in ids:
        j = int(m[i])
        bad = replay_mask(model, X, y, A, j) != y
        assert (bad & ~err).sum() == i and (~bad & err).sum() == b[i]
    np.savez(
        d / "front.npz", constraints=A, best=b[:limit], masks=m[:limit], breaks=ids
    )
    return (
        {
            "seed": seed,
            "errors": err.sum(),
            "budgets": limit,
            "points": len(ids),
            "bestZero": b[0],
            "nodes": s[0],
            "leaves": s[1],
            "pruned": s[2],
            "build": ready - start,
            "seconds": end - ready,
            "audit": time.perf_counter() - end,
        },
        model,
        X,
        y,
    )


def scaled(seed, width, d):
    q, x, y = generate(seed)
    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(17, 32),
        torch.nn.ReLU(),
        torch.nn.Linear(32, width),
        torch.nn.ReLU(),
        torch.nn.Linear(width, 1),
    ).double()
    X = bits(q, 17)
    history = update(model, X, torch.tensor(y, dtype=torch.double), x, x, 120, 0.01)
    torch.save(model.state_dict(), d / "parent.pt")
    (d / "fit.json").write_text(json.dumps(history, allow_nan=False))
    return model, X, y


def main():
    run = native()
    fronts = []
    measures = []
    for width in (16, 32, 64, 128, 256):
        for seed in SEEDS if width == 16 else (10101, 10102, 10109, 10110):
            d = ROOT / f"{seed}-{width}"
            d.mkdir()
            if width == 16:
                data, m, X, y = exact(run, seed, d)
                fronts.append(data)
            else:
                m, X, y = scaled(seed, width, d)
            row = general(m, X, y, d)
            if width == 16:
                row["upper"] = fronts[-1]["bestZero"]
                row["gap"] = row["upper"] - row["accepted"]
                assert row["gap"] >= 0
            measures.append(dict(seed=seed, width=width, **row))
        print(width, len(measures), flush=True)
        if width == 16:
            save("exact", fronts)
            assert sum(v["points"] for v in fronts) == 541
    save("milp", measures)
    (ROOT / "A_passed").touch()


if __name__ == "__main__":
    main()
