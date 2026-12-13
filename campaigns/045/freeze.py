import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from common import ARCH, ROOT, TASKS, seed, seeds


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    rows = [json.loads(t) for t in (ROOT / "ledger.jsonl").read_text().splitlines()]
    assert not any("confirm" in r["job"] for r in rows)
    times = []
    for b in range(1, 5):
        names = [f"{x}dev-{b}" for x in ("", "score-", "verify-")]
        jobs = [r for r in rows if r["job"] in names and r["event"] == "end"]
        assert len(jobs) == 3 and all(r["status"] == 0 for r in jobs)
        times.append(sum(max(r["cpu"], r["wall"]) for r in jobs))
    bound = max(times) * 40
    assert bound < 28000
    resolved = {}
    for phase, n in [("dev", 4), ("confirm", 20)]:
        for b in range(1, n + 1):
            resolved.update(seeds(phase, b))
            for a in ARCH:
                for t in TASKS:
                    for s in range(16):
                        for arm in ("min", "U", "stable"):
                            resolved[
                                f"RF045/{phase}/{b}/{t}/{a}/{s}/{arm}/0/realization"
                            ] = seed(ROOT / f"{phase}-{b}", "realization", t, a, s, arm)
    path = ROOT / "resolved.json"
    with path.open("x") as f:
        json.dump(resolved, f)
    files = [
        p
        for base in ["campaigns/045", "proposals/045"]
        for p in Path(base).iterdir()
        if p.is_file()
    ]
    files.extend(
        [path, ROOT / "cold.dylib", Path("uv.lock"), Path("paper/reproduction.zip")]
    )
    obj = {
        "python": sys.version,
        "numpy": np.__version__,
        "machine": platform.platform(),
        "cpu": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "forecast": bound,
        "development": times,
        "manifest": {str(p): digest(p) for p in files},
    }
    Path("campaigns/045/freeze.json").write_text(json.dumps(obj, indent=2))
    print(bound)


if __name__ == "__main__":
    main()
