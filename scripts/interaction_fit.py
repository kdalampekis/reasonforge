"""Decision 043 A only. Reserve each branch before its one permitted fit."""

import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
from interaction_plan import DEV, OUT, PLAN, STORE, build
from iteration_audit import read
from torch.nn import functional as F
from utility_train import ARCHS, model

from reasonforge.core import digest
from reasonforge.integration import utility as u
from reasonforge.memory import atomic, lock
from reasonforge.training import checkpoint

PIN_PLAN = "6bf6f7c7f8ad49f8b950f68e374f4c538df1310ca3aab4763636e4b4beb0801f"
PRE = OUT / "preflight.json"


def engine(p):
    seed = p["seed"]
    base = DEV / str(seed)
    arch = ARCHS[p["depth"]]
    net = model(arch, seed)
    net.load_state_dict(torch.load(base / arch / "parent.pt", weights_only=True))
    with np.load(base / "inputs.npz") as a:
        return u.Repair(net, a["perm"], a["draws"], np.asarray(p["pool"]), seed)


def project(rows, i, j):
    g, h = rows[i], rows[j]
    raw = rows.sum(0)
    dot = g @ h
    change = bool(dot < 0 and g @ g > 0 and h @ h > 0)
    alt = rows.clone()
    if change:
        alt[i] = g - dot / (h @ h) * h
        alt[j] = h - dot / (g @ g) * g
    total = alt.sum(0)
    zero = bool(total.norm() == 0 or raw.norm() == 0)
    out = total * (raw.norm() / total.norm()) if change and not zero else raw
    return raw, out, change and not zero, zero


def gradients(m, e, s, check):
    params = list(m.parameters())
    loss = F.cross_entropy(m(e.v), e.t, reduction="none")

    def grad(z):
        return torch.cat(
            [a.flatten() for a in torch.autograd.grad(z, params, retain_graph=True)]
        )

    rows = torch.stack([grad(loss[k]) for k in s]).double()
    err = 0.0
    if check:
        ordinary = grad(loss[s].mean())
        err = float((ordinary - rows.mean(0)).abs().max())
        assert err <= 1e-6, err
    return rows, float(loss[s].mean().detach()), err


def pair(p, name, s):
    r, n, y = p["A2"][:3]
    return s.index(r if name.startswith("repeat") else n), s.index(y)


def factorial(e, p, name, s, path):
    m = copy.deepcopy(e.net)
    i, j = pair(p, name, s)
    opt = torch.optim.AdamW(m.parameters(), lr=0.0007)
    trace = []
    vectors = []
    curve = []
    for k in range(40):
        rows, ce, err = gradients(m, e, s, k == 0)
        raw, alt, active, zero = project(rows, i, j)
        update = alt if name.endswith("projected") else raw
        z = m(e.x[k])
        diff = ((z - e.teacher[k]) ** 2).mean(1)
        replay = F.cross_entropy(z, e.y[k]) + 0.1 * (diff * e.good[k]).sum() / e.good[
            k
        ].sum().clamp_min(1)
        opt.zero_grad()
        replay.backward()
        pos = 0
        for v in m.parameters():
            d = update[pos : pos + v.numel()].view_as(v) / 8
            v.grad.add_(d.to(v.dtype))
            pos += v.numel()
        assert pos == len(update) and torch.isfinite(rows).all()
        opt.step()
        curve.append(float(replay.detach()) + ce)
        vectors.append(torch.stack([rows[i], rows[j], raw, alt]).numpy())
        trace.append(
            {
                "step": k + 1,
                "active": active and name.endswith("projected"),
                "zero": zero,
                "dot": float(rows[i] @ rows[j]),
                "cos": float(F.cosine_similarity(rows[i], rows[j], dim=0, eps=1e-30)),
                "raw_norm": float(raw.norm()),
                "alt_norm": float(alt.norm()),
                "check_error": err,
            }
        )
    np.savez_compressed(path, vectors=np.stack(vectors))
    return m, curve, trace


def preflight(plan):
    checks = []
    for p in plan["parents"]:
        e = engine(p)
        for name, s in p["jobs"].items():
            assert len(set(s)) == len(s) and all(0 <= j < e.n for j in s)
            if "_" in name:
                rows, _, err = gradients(e.net, e, s, True)
                i, j = pair(p, name, s)
                raw, alt, _, _ = project(rows, i, j)
                assert torch.allclose(raw.norm(), alt.norm())
                checks.append(err)
    return {
        "max_error": max(checks),
        "checked": len(checks),
        "plan": PIN_PLAN,
        "fit_code": digest(Path(__file__).read_bytes()),
        "repairs": plan["repairs"],
        "steps": plan["steps"],
    }


def train(plan):
    guard = STORE / "reserved.json"
    if guard.exists() or (OUT / "fits.json").exists():
        raise FileExistsError("Stage A already reserved. No retries.")
    atomic(guard, read(PRE))
    results = []
    start = time.monotonic()
    for p in plan["parents"]:
        e = engine(p)
        for name, s in p["jobs"].items():
            folder = STORE / str(p["seed"]) / ARCHS[p["depth"]] / name
            folder.mkdir(parents=True, exist_ok=False)
            atomic(folder / "selected.json", s)
            wall, cpu = time.monotonic(), time.process_time()
            if "_" in name:
                m, curve, trace = factorial(e, p, name, s, folder / "directions.npz")
            else:
                m, curve = e.fit(s)
                trace = []
            elapsed = time.monotonic() - wall
            seconds = time.process_time() - cpu
            assert len(curve) == 40 and np.isfinite(curve).all()
            assert all(torch.isfinite(v).all() for v in m.parameters())
            checkpoint(m, folder / "child.pt")
            atomic(folder / "trace.json", {"curve": curve, "projection": trace})
            results.append(
                {
                    "seed": p["seed"],
                    "depth": p["depth"],
                    "name": name,
                    "wall": elapsed,
                    "cpu": seconds,
                }
            )
    assert len(results) == plan["repairs"] <= 216
    atomic(
        OUT / "fits.json",
        {
            "jobs": results,
            "elapsed": time.monotonic() - start,
            "files": {
                str(f): digest(f.read_bytes())
                for f in STORE.rglob("*")
                if f.is_file() and f.name != ".lock"
            },
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert digest(PLAN.read_bytes()) == PIN_PLAN
    plan = read(PLAN)
    assert build() == plan
    info = preflight(plan)
    print(info, flush=True)
    if sys.argv[1] == "check":
        assert not PRE.exists()
        atomic(PRE, info)
    elif sys.argv[1] == "run":
        assert read(PRE) == info
        with lock(STORE):
            train(plan)
