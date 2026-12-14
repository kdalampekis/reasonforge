"""Read-only reconciliation of saved Decision 046 outputs, standard library."""

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

P = Path("campaigns/046")
T = P / "tables"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(path, base=Path(".")):
    rows = path.read_text().splitlines()
    for line in rows:
        h, n = line.split(maxsplit=1)
        assert digest(base / n) == h, n
    return len(rows)


assert check(T / "raw.sha256") == 80
assert check(P / "inputs.sha256") == 12
proposal = Path("proposals/046")
assert (
    digest(proposal / "SHA256SUMS")
    == "f1678519f3ae8b8b4b5837e846c2f93b43e8931acd5d0d15bfc267625618658d"
)
assert check(proposal / "SHA256SUMS", proposal) == 4


def table(p):
    with p.open() as f:
        return list(csv.DictReader(f))


assert len(table(proposal / "investigations.csv")) == 22
ledger = [json.loads(s) for s in (T / "ledger.jsonl").read_text().splitlines()]
assert [x["job"] for x in ledger if x.get("status", 0)] == ["verify-1", "factor-1"]
assert all(x.get("fits") == 0 for x in ledger[::2])
assert not any(x["phase"] == "C" for x in ledger)
limits = json.loads((proposal / "limits.json").read_text())
for phase, limit in limits["phases"].items():
    for k, item in [("cpu", "cpu"), ("rows", "q"), ("semantic", "checks")]:
        assert sum(x.get(item, 0) for x in ledger if x["phase"] == phase) <= limit[k]
raw = Path("artifacts/046")
for p in T.glob("*.csv"):
    assert digest(p) == digest(
        raw
        / ("reconcile-1" if p.stem in ["contrasts", "pareto"] else "audit-1")
        / p.name
    )
g = json.loads((T / "gate.json").read_text())
assert g == json.loads((raw / "gate-1/gate.json").read_text())
for b in range(4):
    rows = table(
        raw / ("factor-retry-1" if b == 0 else f"factor-{b + 1}") / "private.csv"
    )
    for j, arm in enumerate(g["arms"]):
        a = [x for x in rows if x["arm"] == arm and x["cap"] == "0"]
        assert len({(x["i"], x["r"]) for x in a}) == len(a) == 256
        assert (
            abs(statistics.mean(float(x["y"]) for x in a) * 16 - g["hits"][b][j])
            < 1e-12
        )
        assert statistics.mean(int(x["wall"]) for x in a) == g["ns"][b][j]
for j in range(1, 5):
    gains = [x[0] - x[j] for x in g["hits"]]
    assert (statistics.mean(gains) >= 0.25 and sum(x > 0 for x in gains) >= 3) == g[
        "pass"
    ][j - 1]
assert (
    g["pass"] == [False, True, True, True]
    and not g["eligible"]
    and not any(g["dominates"])
)
old = Path("campaigns/045/tables")
units: dict = defaultdict(list)
for s in table(old / "slots.csv"):
    units[s["block"], s["task"], s["arch"]].append(s)
for parent in table(old / "parents.csv"):
    unit = units[parent["block"], parent["task"], parent["arch"]]
    assert len(unit) == 16
    for name in ["H1", "H2", "H3", "H4"]:
        assert math.isclose(
            sum(float(x[name]) for x in unit), float(parent[name]), abs_tol=1e-12
        )
print(
    "046 verified. 80 local hashes, 12 inputs, 22 obligations, 160 historical parents, 5120 fixed scores. C skipped."
)
