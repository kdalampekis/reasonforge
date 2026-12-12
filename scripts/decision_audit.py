"""Read-only, post-fit forensic analysis. Never import into training."""

import json
from pathlib import Path

import numpy as np
import torch
from forensics import independent, load

from reasonforge.core import Table, digest
from reasonforge.data import world
from reasonforge.explain import certify, independence
from reasonforge.p3.changes import Cubes, explain_changes, partition
from reasonforge.p3.domain import Reason, dependence, mutable, project

ROOT = Path("artifacts/strategies_v1")
OUT = Path("artifacts/decision_audit_v1")
REPORT = Path("results/p3")


def changes(key: str, before: Cubes, p: np.ndarray, y: np.ndarray) -> dict:
    category = partition(before.p, p, y)
    pairs, summary = explain_changes(before, p, y)
    assert summary["improved"] - summary["corrupted"] == int(
        (before.p != y).sum() - (p != y).sum()
    )
    file = OUT / (key + ".npz")
    np.savez_compressed(
        file,
        partition=category.astype(np.uint8),
        reasons=pairs.astype(np.uint16),
        old=before.p.astype(np.uint8),
        new=p.astype(np.uint8),
    )
    return {"key": key, "sha": digest(file.read_bytes()), **summary}


def previous() -> list:
    d = world("D0")
    out = []
    for file in sorted(Path("artifacts/pilot_v1").glob("D0*/done.json")):
        base = file.parent
        rows = json.loads(file.read_text())["rows"]
        for r in rows:
            w = load(base / (r["method"] + ".pt"), 12, r["model"])
            p = independent(d.X, w)
            if r["method"] == "I0":
                before = Cubes(p)
            else:
                out.append(changes(base.name + "_" + r["method"], before, p, d.y))
        hp = Path("artifacts/head_v1") / (base.name + ".json")
        if hp.exists():
            h = json.loads(hp.read_text())
            if h["status"] == "OPTIMAL":
                w = load(base / "I0.pt", 12, h["parent"])
                w[-1][0][1] += h["step"][:-1]
                w[-1][1][1] += h["step"][-1]
                out.append(
                    changes(base.name + "_I12", before, independent(d.X, w), d.y)
                )
    return out


def redundant() -> list:
    d = world("D1")
    out = []
    for f in sorted(Path("artifacts/f2_v1").glob("*/results.json")):
        a = json.loads(f.read_text())
        r = Reason(a["sample"], tuple(a["S"]), a["class"])
        support = r.mask(d)
        record = {
            "seed": a["seed"],
            "S": r.fixed,
            "values": d.X[r.sample, list(r.fixed)].tolist(),
            "support": int(support.sum()),
            "label": r.label,
            "arms": [],
        }
        for arm in a["arms"]:
            p = independent(d.X, load(f.parent / (arm["arm"] + ".pt"), 64, arm["hash"]))
            violations = np.flatnonzero(support & (p != r.label))
            codes = []
            for m in (d.mask, (5, 16, 61)):
                dep = dependence(d, p, m)
                u, v = dep["pair"]
                codes.append(
                    {
                        "mask": m,
                        "pairs": dep["pairs"],
                        "sensitive": dep["sensitive"],
                        "example": [u, v],
                        "changed": np.flatnonzero(d.X[u] != d.X[v]).tolist(),
                        "outputs": [int(p[u]), int(p[v])],
                        "matches": [bool(support[u]), bool(support[v])],
                    }
                )
            record["arms"].append(
                {
                    "model": arm["hash"],
                    "violations": violations.tolist(),
                    "codes": codes,
                }
            )
        out.append(record)
    return out


def audit() -> None:
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    summary = previous()
    (REPORT / "redundant.json").write_text(json.dumps(redundant(), indent=2))
    count = 0
    for f in sorted(ROOT.glob("*_*/done.json")):
        path = f.parent
        d = world("D0" if path.name.startswith("D0") else "D1")
        info = json.loads((path / "inputs.json").read_text())
        a = json.loads(f.read_text())
        for file, h in a["hashes"].items():
            assert digest((path / file).read_bytes()) == h
        old = np.load(path / "base.npy")
        r = info["reasons"][0]
        if info["task"] == "D0":
            before = Cubes(old)
        for row in a["rows"]:
            arm = row["arm"]
            p = np.load(path / (arm + ".npy"))
            if arm == "project":
                replay = project(d, old, np.array(info["arms"][arm]))
            elif arm == "cegis":
                step = next(z["step"] for z in reversed(row["trace"]) if "step" in z)
                w = load(path / "base.pt", 12, a["rows"][0]["model"])
                w[-1][0][1] += step[:-1]
                w[-1][1][1] += step[-1]
                replay = independent(d.X, w)
            else:
                replay = independent(
                    d.X, load(path / (arm + ".pt"), d.X.shape[1], row["model"])
                )
            assert np.array_equal(p, replay)
            t = Table(d.X, p)
            assert row["table"] == t.id
            assert (
                t.check(d.X[r["sample"]], tuple(r["fixed"]), r["label"]).status
                == row["L2"]["status"]
            )
            certify(t, r["sample"], tuple(row["new_reason"]))
            for i, mask in enumerate(
                (d.mask, tuple(j for j in mutable(d) if j not in d.mask), mutable(d))
            ):
                assert independence(t, mask)["status"] == row["L3"][i]["status"]
            if info["task"] == "D0" and arm != "base":
                summary.append(changes(path.name + "_" + arm, before, p, d.y))
                if arm == "iterative":
                    for step in row["trace"]:
                        name = f"round{step['round']}"
                        z = independent(
                            d.X, load(path / (name + ".pt"), 12, step["model"])
                        )
                        summary.append(changes(path.name + "_" + name, before, z, d.y))
            count += 1
        print(path.name, count, flush=True)
    (REPORT / "changes.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in summary)
    )
    print(
        count,
        "deployments",
        len(summary),
        "Boolean partitions including rounds and prior repairs",
    )


if __name__ == "__main__":
    audit()
