"""Score only previously collected local episodes and fingerprint the proposed protocol."""

from functools import lru_cache
from pathlib import Path

import iteration_audit
from adaptation import CELLS
from iteration_audit import read, save
from local_science import acquire
from mechanism_audit import OUT
from vision_train import SEEDS

from reasonforge.core import digest
from reasonforge.memory import atomic


@lru_cache
def counts(seed, action):
    tool, gate = action.split("_")
    events = acquire(seed, tool, gate == "filter")
    return sum(e[-1] for e in events[:8]), sum(e[-1] for e in events[8:])


def score(row):
    first, second = row["rounds"]
    seed = row["seed"]
    before, repeat = counts(seed, first["action"])
    after = counts(seed, second["action"])[1]
    assert (
        before == first["hits"] and after == second["hits"] and repeat == row["repeat"]
    )
    return {
        "success": int(before > 0),
        "switch": int(first["action"] != second["action"]),
        "round1": before,
        "round2": after,
        "repeat": repeat,
        "net": after - repeat,
        "oracle_gap": counts(seed, "failure_filter")[1] - after,
    }


if __name__ == "__main__":
    rows = []
    for cell in CELLS:
        for role in ["random", "single", "heuristic"] + (
            ["team", "memory"] if cell == "000" else []
        ):
            for seed in SEEDS:
                data = read(f"artifacts/adapt_v7/{cell}/{role}/{seed}/record.json")
                rows.append({"cell": cell, "role": role, "seed": seed, **score(data)})
    iteration_audit.OUT = OUT
    save("feedback", rows)
    files = [
        "scripts/adaptation.py",
        "scripts/local_science.py",
        "scripts/scientist.py",
        "scripts/stress.py",
        "scripts/adaptive_pilot.py",
        "scripts/feedback_audit.py",
        "configs/adaptive_pilot.json",
        "configs/scientist.json",
        "configs/local_science.json",
        "configs/strong_pilot.json",
        "src/reasonforge/discovery/scientist.py",
        "src/reasonforge/integration/provider.py",
        "src/reasonforge/lab/operators.py",
    ]
    assert read("configs/strong_pilot.json")["enabled"] is False
    assert all(
        read("configs/adaptive_pilot.json")[k]["approved"] is False
        for k in ("smoke", "comparison")
    )
    atomic(
        OUT / "protocol_hashes.json", {f: digest(Path(f).read_bytes()) for f in files}
    )
