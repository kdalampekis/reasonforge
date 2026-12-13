"""Static proposal checks only. No data, seed derivation, models or trials."""

import csv
import hashlib
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if not __debug__:
        raise RuntimeError("Assertions required")
    for entry in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = entry.split()
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    with (ROOT / "investigations.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == [f"{i:02}" for i in range(1, 23)]
    assert all(
        len(r) == 6 and all(r.values()) and r["execution"] == "PENDING" for r in rows
    )
    assert {r["phase"] for r in rows} == set("ABCD")
    limits = json.loads((ROOT / "limits.json").read_text())
    assert limits["execution_authorized"] is False
    caps = limits["aggregate"]
    phase = limits["phases"]
    for name, key in [
        ("cpu", "cpu_core_seconds"),
        ("rows", "classifier_rows"),
        ("semantic", "semantic_evaluations"),
    ]:
        assert sum(p[name] for p in phase.values()) == caps[key]
    for key in ["paid_usd", "gpu_seconds", "network_bytes", "protected_holdout_access"]:
        assert caps[key] == 0
    b, c = limits["development"], limits["confirmation"]
    assert c["arms"] == ["CM-S", "CA-S", "CM-U", "AD-S", "CA-D"]
    arms = len(c["arms"])
    n = b["dimensions"]

    def universe(k: int) -> int:
        return sum(comb(n, i) for i in range(k + 1))

    assert universe(3) == 697 and b["prefixes"][-1] == 696
    assert sum(comb(c["dimensions"], k) for k in (1, 2, 3)) == 987
    trials = b["slots"] * b["replicates"]
    live = trials * (
        3 * universe(3) + universe(1) + universe(2) + arms * (1 + c["edited_queries"])
    ) + b["slots"] * b["time_repetitions"] * len(b["time_ns"]) * arms * universe(3)
    sem = b["slots"] * universe(3) + trials * 3 * 3 * 6 * max(b["semantic_caps"])
    assert live < phase["B"]["rows"] and sem < phase["B"]["semantic"]
    fits = c["blocks"] * c["tasks"] * c["architectures"]
    assert fits == caps["new_fit_starts"]
    assert fits * c["steps"] == caps["optimizer_steps"]
    assert fits * c["steps"] * c["batch"] == caps["training_examples"]
    calls = (
        fits
        * c["slots_per_parent"]
        * c["replicates"]
        * arms
        * (1 + c["edited_queries"])
    )
    assert calls < phase["C"]["rows"]
    assert fits * c["slots_per_parent"] * 988 < phase["C"]["semantic"]
    print(
        "22 pending obligations. B structural forecast",
        live,
        "C live rows",
        calls,
        "C fit ceiling",
        fits,
    )
    print("Manifest", hashlib.sha256((ROOT / "SHA256SUMS").read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
