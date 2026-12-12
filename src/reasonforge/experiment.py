import copy
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from pydantic import Field

from .core import Record, Table, array_id, digest, environment
from .counterexamples import edits
from .data import World, world
from .explain import families, greedy, independence, minimum
from .memory import atomic, event, lock
from .solver import encode, exact, query
from .training import checkpoint, fit, network, quantize


class Config(Record):
    id: str = Field(pattern=r"^[a-zA-Z0-9_]+$")
    seeds: tuple[int, ...] = Field(min_length=1, max_length=5)
    instances: int = Field(ge=1, le=20)
    epochs: int = Field(ge=1, le=10)
    smoke: bool


def metrics(d: World, p: np.ndarray, sets: dict, old: np.ndarray) -> dict:
    ans: dict = {}
    for name, idx in sets.items():
        y = d.y[idx]
        pred = p[idx]
        ans[name] = float(np.mean(y == pred))
        if name == "independent":
            recall = [float(np.mean(pred[y == c] == c)) for c in (0, 1)]
            precision = [
                float(np.sum((pred == c) & (y == c)) / max(1, np.sum(pred == c)))
                for c in (0, 1)
            ]
            ans.update(
                recall=recall,
                precision=precision,
                macro_f1=sum(
                    a * b / max(1e-12, a + b) for a, b in zip(recall, precision)
                ),
                drift=float(np.mean(old[idx] != pred)),
            )
            groups = []
            for c in (0, 1):
                for aligned in (False, True):
                    m = (y == c) & ((d.codes[idx] == 7 * c) == aligned)
                    if m.any():
                        groups.append(
                            [c, aligned, int(m.sum()), float(np.mean(pred[m] == c))]
                        )
            ans["groups"] = groups
            ans["worst"] = min(g[-1] for g in groups)
    dev = d.split == "dev"
    before = set(d.source[dev & (old != d.y)])
    after = set(d.source[dev & (p != d.y)])
    ans["new_failures"] = sorted(map(int, after - before))
    return ans


def discover(t: Table, d: World, pool: np.ndarray, n: int, seed: int) -> tuple:
    records = []
    for j in pool[:n].tolist():
        S = greedy(t, j)
        cov = int(np.all(t.X[:, S] == t.X[j, list(S)], axis=1).sum())
        batch = edits(d, t, j, S, pool, seed)
        records.append((bool(batch["I3"]), cov, -len(S), j, S, batch))
    _, _, _, j, S, batch = max(records, key=lambda r: r[:3])
    return (
        j,
        S,
        batch,
        [
            {"sample": a, "S": b, "coverage": cov, "attempts": e}
            for _, cov, _, a, b, e in records
        ],
    )


def trial(root: Path, cfg: Config, name: str, clean: bool, seed: int) -> dict:
    start = time.perf_counter()
    d = world(name)
    rho = -1 if clean else (0.99 if name == "D0" else 0.95)
    train = d.draw(
        "train", 512 if cfg.smoke else (4096 if name == "D0" else 8000), rho, seed
    )
    pool = np.array(list(dict.fromkeys(d.draw("repair", 1000, rho, seed + 1).tolist())))
    sets = {
        k: d.draw("dev", 1000 if k == "iid" else 2000, r, seed + offset)
        for offset, (k, r) in enumerate(
            [("iid", rho), ("independent", -1), ("reverse", 0 if name == "D1" else 1)],
            2,
        )
    }
    if name == "D0":
        # Complement the three nuisance coordinates of aligned dev draws.
        sets["reverse"] ^= 7 << 8
    X = torch.tensor(d.X, dtype=torch.float32)
    Y = torch.tensor(d.y)
    net = network(X.shape[1], seed)
    curve = fit(
        net,
        X,
        Y,
        train,
        sets["iid"],
        seed,
        3 if cfg.smoke else (40 if name == "D0" else 30),
    )
    checkpoint(net, root / "I0.pt")
    event(root, "I0", "BASELINE_READY")
    layers = quantize(net)
    old = exact(d.X, layers).argmax(1)
    t = Table(d.X, old)
    j, S, batch, records = discover(t, d, pool, cfg.instances, seed)
    x, c = d.X[j], int(old[j])
    event(root, "I0", "EXPLANATION_READY", sample=j, S=S)
    opt = minimum(t, j)
    fam = families(t, j, 4096 if name == "D0" else 256)
    neighbors = np.tile(x, (len(x), 1)) ^ np.eye(len(x), dtype=int)
    occ = np.abs(exact(neighbors, layers)[:, c] - exact(x[None], layers)[0, c])
    baselines = {}
    for key, inds in [
        ("occlusion", np.argsort(-occ)[: len(S)]),
        ("random", np.random.default_rng(seed).permutation(len(x))[: len(S)]),
        ("oracle", np.array(d.mask)),
    ]:
        subset = tuple(inds.tolist())
        baselines[key] = {
            "S": subset,
            "result": t.check(x, subset, c).model_dump(),
            "overlap": len(set(S) & set(subset)),
        }
    event(root, "I0", "DIAGNOSED", validated=len(batch["I3"]))
    witnesses = []
    for i, k in batch["I3"]:
        witnesses.append(
            {
                "source": int(d.source[i]),
                "split": "repair",
                "rows": [i, k],
                "original": d.X[i].tolist(),
                "modified": d.X[k].tolist(),
                "mask": np.flatnonzero(d.X[i] != d.X[k]).tolist(),
                "truth": int(d.y[k]),
                "oracle": "geometry/Boolean-v1",
                "prediction": [int(old[i]), int(old[k])],
            }
        )
    event(root, "I0", "WITNESSES_READY" if witnesses else "UNRESOLVED")
    np.savez(
        root / "splits.npz",
        train=train,
        repair=pool,
        iid=sets["iid"],
        independent=sets["independent"],
        reverse=sets["reverse"],
    )
    details = {
        "world": d.manifest(),
        "rho": rho,
        "duplicates": len(train) - len(np.unique(train)),
        "train_hash": array_id(train),
        "discovery": records,
        "queries": [r.model_dump() for r in t.calls],
        "witnesses": witnesses,
        "comparators": baselines,
        "family": fam,
        "minimum": opt,
        "sample": j,
        "class": c,
        "S": S,
        "x": x.tolist(),
    }
    atomic(root / "evidence.json", details)
    rows: list[dict] = []
    for method in ["I0"] + ([f"I{i}" for i in range(1, 7)] if witnesses else []):
        tick = time.perf_counter()
        candidate = copy.deepcopy(net)
        path = root / f"{method}.pt"
        if method != "I0":
            event(root, method, "REPAIR_QUEUED", parent="I0")
            pairs = (
                np.array(batch["I4" if method == "I6" else method])
                if method in ("I2", "I3", "I4", "I6")
                else None
            )
            curve = fit(
                candidate,
                X,
                Y,
                train,
                sets["iid"],
                seed + 100,
                cfg.epochs,
                method,
                pairs,
                S,
            )
            checkpoint(candidate, path)
            event(root, method, "TRAINED")
        weights = quantize(candidate)
        pred = exact(d.X, weights).argmax(1)
        with torch.no_grad():
            fp = candidate(X).argmax(1).numpy()
        table = Table(d.X, pred)
        target = table.check(x, S, c)
        full = (
            query(
                x,
                S,
                c,
                lambda v, w=weights: encode(v, w),
                lambda z, w=weights: int(exact(z[None], w).argmax(1)[0]),
                500,
            )
            if name == "D1"
            else target
        )
        if full.status == "ERROR" or (
            full.status == "PROVED" and target.status != "PROVED"
        ):
            raise RuntimeError("solver inconsistency")
        new = greedy(table, j)
        score = metrics(d, pred, sets, old)
        decision = "BASELINE"
        if rows:
            b = rows[0]
            ok = (
                target.status == "REFUTED"
                and score["iid"] >= b["iid"] - 0.02
                and (
                    score["independent"] > b["independent"]
                    or score["worst"] > b["worst"]
                )
                and not score["new_failures"]
            )
            decision = "ACCEPTED" if ok else "REJECTED"
        flips = {
            arm: sum(int(pred[a] != pred[b]) for a, b in pairs_)
            for arm, pairs_ in batch.items()
            if arm != "failed"
        }
        row = {
            "method": method,
            "dataset": name,
            "clean": clean,
            "seed": seed,
            "model": digest(path.read_bytes()),
            "table": table.id,
            "parent": rows[0]["model"] if rows else None,
            "decision": decision,
            "status": target.status,
            "box": full.status,
            "S": S,
            "new": new,
            "witnesses": len(witnesses),
            "corrected": sum(int(pred[k] == d.y[k]) for _, k in batch["I3"]),
            "flip_counts": flips,
            "disagreement": int((fp != pred).sum()),
            "distance": sum(
                float((a.detach() - b.detach()).square().sum())
                for a, b in zip(candidate.parameters(), net.parameters())
            )
            ** 0.5,
            "dependence": independence(table, d.mask),
            "seconds": time.perf_counter() - (tick if rows else start),
            **score,
        }
        atomic(
            root / f"{method}.json",
            {
                "row": row,
                "curve": curve,
                "queries": [r.model_dump() for r in table.calls],
                "full": full.model_dump(),
            },
        )
        event(root, method, "EVALUATED", metrics=row)
        event(root, method, decision)
        rows.append(row)
    return {
        "rows": rows,
        "duration": time.perf_counter() - start,
        "hashes": {
            p.name: digest(p.read_bytes())
            for p in root.iterdir()
            if p.suffix in (".json", ".pt", ".npz")
        },
    }


def run(cfg: Config, base: Path = Path("artifacts")) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = base / cfg.id
    with lock(root):
        manifest = root / "manifest.json"
        src = {
            p.name: digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")
        }
        data = {
            "config": cfg.model_dump(mode="json"),
            "environment": environment(),
            "src": src,
            "lock": digest(Path("uv.lock").read_bytes()),
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "diff": digest(subprocess.check_output(["git", "diff", "HEAD"])),
        }
        if manifest.exists():
            prior = json.loads(manifest.read_text())
            if any(
                data[k] != prior[k] for k in ("config", "environment", "src", "lock")
            ):
                raise ValueError("campaign frozen")
        else:
            atomic(manifest, data)
        for seed in cfg.seeds:
            for name in ("D0", "D1"):
                for clean in (False, True):
                    key = f"{name}_{'clean' if clean else 'planted'}_{seed}"
                    folder = root / key
                    done = folder / "done.json"
                    if done.exists():
                        for file, h in json.loads(done.read_text())["hashes"].items():
                            if digest((folder / file).read_bytes()) != h:
                                raise ValueError("artifact changed")
                        continue
                    if folder.exists():
                        folder.rename(root / f"failed_{key}_{time.time_ns()}")
                    folder.mkdir()
                    event(folder, key, "CREATED")
                    try:
                        result = trial(folder, cfg, name, clean, seed)
                        atomic(done, result)
                        print(
                            key,
                            [
                                (a["method"], a["status"], a["independent"])
                                for a in result["rows"]
                            ],
                            flush=True,
                        )
                    except Exception as exc:
                        event(folder, key, "ERROR", error=repr(exc))
                        raise
