"""Replay all checkpoints and edited pairs, independently of the training loop."""

import json
from pathlib import Path

import numpy as np
import torch

from reasonforge.core import Table, digest
from reasonforge.counterexamples import validate
from reasonforge.data import world
from reasonforge.experiment import metrics
from reasonforge.explain import certify
from reasonforge.solver import exact
from reasonforge.training import network, quantize


def audit(root: Path) -> list:
    rows = []
    for path in sorted(root.glob("D*/done.json")):
        folder = path.parent
        done = json.loads(path.read_text())
        for f, h in done["hashes"].items():
            assert digest((folder / f).read_bytes()) == h
        e = json.loads((folder / "evidence.json").read_text())
        d = world(folder.name[:2])
        idx = np.load(folder / "splits.npz")
        sets = {k: idx[k] for k in ("iid", "reverse", "independent")}
        for k in idx.files:
            assert np.all(d.split[idx[k]] == (k if k in ("repair", "train") else "dev"))
        j = e["sample"]
        S = tuple(e["S"])
        assert j in idx["repair"]
        for row in done["rows"]:
            arm = row["method"]
            net = network(d.X.shape[1], 0)
            net.load_state_dict(torch.load(folder / f"{arm}.pt", weights_only=True))
            p = exact(d.X, quantize(net)).argmax(1)
            t = Table(d.X, p)
            assert t.id == row["table"]
            assert t.check(d.X[j], S, e["class"]).status == row["status"]
            if arm == "I0":
                old = p
                certify(t, j, S)
                if e["minimum"] is not None:
                    certify(t, j, tuple(e["minimum"]))
                for w in e["witnesses"]:
                    i, k = w["rows"]
                    assert validate(d, t, i, np.array(w["modified"])) == k
                    assert (
                        np.all(d.X[k, list(S)] == d.X[j, list(S)])
                        and p[k] == p[j] != d.y[k]
                    )
            else:
                assert row["distance"] > 0 and row["parent"] == done["rows"][0]["model"]
            assert all(row[k] == v for k, v in metrics(d, p, sets, old).items())
            rows.append(row)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    runs = audit(Path("artifacts/pilot_v1"))
    assert sum(r["method"] == "I0" for r in runs) == 20
    print(len(runs), "checkpoints replayed")
