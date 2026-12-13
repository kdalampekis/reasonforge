"""Post-lock descriptive exports. No training, prediction, selection or live timing."""

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

O = Path(__file__).parent / "tables"
D = Path("artifacts/045")


def table(name, rows):
    with (O / name).open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def records(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def read(name):
    with (O / name).open() as f:
        return list(csv.DictReader(f))


def main():
    O.mkdir()
    assert (D / "summary-confirm/decision").exists()
    checks = json.loads((O.parent / "freeze.json").read_text())["manifest"]
    for k, h in checks.items():
        assert hashlib.sha256(Path(k).read_bytes()).hexdigest() == h
    jobs = records(D / "ledger.jsonl")
    assert all(not r.get("status") for r in jobs)
    for folder in ["summary-history", "summary-dev", "summary-confirm"]:
        for item in (D / folder).iterdir():
            if item.suffix in (".csv", ".json") or item.name == "decision":
                shutil.copyfile(
                    item, O / (("dev-" if folder == "summary-dev" else "") + item.name)
                )
    for filename in ["lock.json", "ledger.jsonl"]:
        shutil.copyfile(D / filename, O / filename)
    with (O / "raw.sha256").open("x") as f:
        for path in sorted(D.rglob("*")):
            if path.is_file():
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path, file=f)
    raw = read("parents.csv")
    costs = read("cost.csv")
    effects = []
    grid = []
    allrows = []
    for j in range(1, 21):
        rows = json.loads((D / f"score-confirm-{j}/scores.json").read_text())
        assert len(rows) == 128
        for r in rows:
            allrows.append(
                {"block": j, **{k: v for k, v in r.items() if not isinstance(v, list)}}
            )
    table("slots.csv", allrows)
    assert len({r["u"] for r in allrows}) == 320
    for t in ("all", "T0", "T1", "T2", "T3"):
        for a in ("all", "ReLU", "Tanh"):
            col = [
                r for r in raw if t in ("all", r["task"]) and a in ("all", r["arch"])
            ]
            for i, key in enumerate(["H1", "H2", "H3", "H4"]):
                lhs, rhs = [
                    ("Kmin", "KU"),
                    ("Kmin", "Kstable"),
                    ("exact128", "adaptive128"),
                    ("exact0", "adaptive0"),
                ][i]
                x = np.array([float(r[key]) for r in col]).reshape(20, -1).mean(1)
                left = np.mean([float(r[lhs]) for r in col])
                right = np.mean([float(r[rhs]) for r in col])
                assert abs(left - right - x.mean()) < 1e-12
                ci = np.quantile(
                    np.random.default_rng(45019).choice(x, (50000, 20)).mean(1),
                    [0.025, 0.975],
                )
                effects.append(
                    {
                        "task": t,
                        "arch": a,
                        "test": key,
                        "left": left,
                        "right": right,
                        "effect": x.mean(),
                        "lo": ci[0],
                        "hi": ci[1],
                        "wins": sum(x > 0),
                        "ties": sum(x == 0),
                        "min": x.min(),
                        "max": x.max(),
                    }
                )
    table("effects.csv", effects)
    for name in ["exact", "adaptive", "random", "informed"]:
        for k in ["16", "64", "128", "256", "696", "0"]:
            cells = [r for r in costs if r["policy"] == name and r["k"] == k]
            grid.append(
                {
                    "policy": name,
                    "k": k,
                    **{
                        m: np.mean([float(r[m]) for r in cells])
                        for m in [
                            "executed",
                            "cpu_ms",
                            "wall_ms",
                            "checks",
                            "hit",
                            "skip",
                            "rejected",
                        ]
                    },
                    "late": sum(int(r["late"]) for r in cells),
                }
            )
    table("frontier.csv", grid)
    totals = {
        key: sum(r.get(key, 0) for r in jobs)
        for key in ["checks", "q", "fits", "updates", "examples", "cpu", "wall", "mb"]
    }
    totals["rss"] = max(r.get("peak", 0) for r in jobs)
    totals["disk"] = jobs[-1]["disk"]
    totals["actual_private_rows"] = 0
    for prefix, count in [("dev-", 4), ("", 20)]:
        totals["actual_private_rows"] += sum(
            round(float(r["executed"]) * int(r["n"]))
            for r in read(prefix + "cost.csv")
            if r["k"] in ("696", "0")
        )
    totals["actual_rows"] = (
        totals["actual_private_rows"] + 2 * 3072 * 697 + 633600 + 3 * 8 * 697 * 2
    )
    totals["phases"] = {
        phase: {
            key: sum(r.get(key, 0) for r in jobs if r["phase"] == phase)
            for key in ["cpu", "q"]
        }
        for phase in {r["phase"] for r in jobs}
    }
    (O / "resources.json").write_text(json.dumps(totals, indent=2))
    print(totals)


if __name__ == "__main__":
    main()
