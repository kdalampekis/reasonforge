"""F2 exact single-code knockout controls, no fitting."""

import json
from pathlib import Path

import numpy as np
from forensics import independent, load

from reasonforge.core import Table
from reasonforge.data import world
from reasonforge.experiment import metrics
from reasonforge.p3.domain import dependence


def main() -> None:
    d = world("D1")
    rows = []
    codes = (d.mask, (5, 16, 61))
    for seed in (11, 23, 37, 53, 71):
        path = Path(f"artifacts/f2_v1/{seed}")
        a = json.loads((path / "results.json").read_text())
        sha = a["arms"][0]["hash"]
        idx = np.load(path / "splits.npz")
        sets = {k: idx[k] for k in ("iid", "independent", "reverse")}
        for i, mask in enumerate(codes):
            w = load(path / "I0.pt", 64, sha)
            old = independent(d.X, w)
            w[0][0][:, list(mask)] = 0
            p = independent(d.X, w)
            check = Table(d.X, p)
            target = check.check(d.X[a["sample"]], tuple(a["S"]), a["class"])
            dep = [dependence(d, p, m) for m in codes]
            if dep[i]["pairs"]:
                raise RuntimeError("knockout failed")
            rows.append(
                {
                    "seed": seed,
                    "parent": sha,
                    "deleted": mask,
                    "table": check.id,
                    "target": target.model_dump(),
                    "pairs": [r["pairs"] for r in dep],
                    "witnesses": [r["pair"] for r in dep],
                    "metrics": metrics(d, p, sets, old),
                }
            )
            print(
                seed,
                mask,
                rows[-1]["pairs"],
                target.status,
                rows[-1]["metrics"]["independent"],
            )
    Path("results/p3/knockout.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
