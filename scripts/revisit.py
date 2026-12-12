import json
from pathlib import Path

import numpy as np
from forensics import independent, load

from reasonforge.core import Table
from reasonforge.data import world
from reasonforge.explain import certify, greedy, independence
from reasonforge.lab.bounds import bounded
from reasonforge.memory import atomic


def main() -> None:
    d = world("D0")
    records = []
    for rec in json.loads(Path("results/p3/families.json").read_text()):
        if rec["kind"] != "mlp":
            continue
        seed = rec["seed"]
        folder = Path(f"artifacts/strategies_v1/D0_{seed}")
        inputs = json.loads((folder / "inputs.json").read_text())
        old = np.load(folder / "base.npy")
        w = load(
            folder / "base.pt",
            12,
            json.loads((folder / "base.json").read_text())["row"]["model"],
        )
        assert (
            np.array_equal(old, independent(d.X, w))
            and Table(d.X, old).id == rec["table"]
        )
        target = bounded(w, d.X[rec["sample"]], tuple(rec["reason"]), rec["label"])
        pilot = Path(f"artifacts/pilot_v1/D0_planted_{seed}")
        idx = np.load(pilot / "splits.npz")
        anchors = idx["train"][old[idx["train"]] == d.y[idx["train"]]]
        rows = {}
        for arm in ("single", "complete", "multi", "preserve", "project"):
            new = np.load(folder / (arm + ".npy"))
            if arm != "project":
                row = json.loads((folder / (arm + ".json")).read_text())["row"]
                assert np.array_equal(
                    new,
                    independent(d.X, load(folder / (arm + ".pt"), 12, row["model"])),
                )
            ids = inputs["arms"][arm]
            C = (old == d.y) & (new != d.y)
            I = (old != d.y) & (new == d.y)
            iid = idx["iid"]
            flags = d.codes[iid] == 7 * d.y[iid]
            margins = []
            if arm == "project":
                for i in np.unique(d.source):
                    m = d.source == i
                    if d.split[np.flatnonzero(m)[0]] == "dev":
                        maj = int(old[m].sum() * 2 > m.sum())
                        assert np.all(new[m] == maj)
                        margins.append(int(d.y[m][0] != maj))
            rows[arm] = {
                "pool": np.bincount(d.y[ids], minlength=2).tolist(),
                "C": np.bincount(d.y[C], minlength=2).tolist(),
                "I": np.bincount(d.y[I], minlength=2).tolist(),
                "anchor_regressions": int(C[anchors].sum()),
                "iid_losses": int(C[iid].sum()),
                "iid_gains": int(I[iid].sum()),
                "aligned_losses": int((C[iid] & flags).sum()),
                "wrong_majority": sum(margins),
                "dependency": independence(Table(d.X, new), d.mask),
            }
        records.append(
            {
                "seed": seed,
                "query": rec["real"]["query"],
                "table": rec["table"],
                "new_box": target,
                "arms": rows,
            }
        )
        print(seed, target, flush=True)
    controls = []
    d = world("D1")
    for rec in json.loads(Path("results/p3/knockout.json").read_text()):
        p = Path("artifacts/f2_v1") / str(rec["seed"])
        a = json.loads((p / "results.json").read_text())
        w = load(p / "I0.pt", 64, rec["parent"])
        S = tuple(a["S"])
        j = a["sample"]
        certify(Table(d.X, independent(d.X, w)), j, S)
        w[0][0][:, rec["deleted"]] = 0
        t = Table(d.X, independent(d.X, w))
        kept = tuple(i for i in S if i not in rec["deleted"])
        assert (
            t.id == rec["table"]
            and independence(t, tuple(rec["deleted"]))["status"] == "PROVED"
        )
        result = t.check(d.X[j], kept, a["class"])
        assert result.status == "PROVED"
        controls.append(
            {
                "seed": rec["seed"],
                "old": S,
                "deleted": rec["deleted"],
                "kept": kept,
                "reduced": result.model_dump(),
                "new": greedy(t, j),
            }
        )
    atomic(Path("results/next/revisit.json"), {"audit": records, "knockout": controls})


if __name__ == "__main__":
    main()
