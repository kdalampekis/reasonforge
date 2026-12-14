"""Post hoc check that the frozen cap-zero edits fixed the same target used in E01."""

import json

import numpy as np

from internal.domain import ROOT, SEEDS, bits, write
from transfer.verify import forward


def audit(seed):
    d = ROOT / str(seed)
    diag = np.load(d / "diagnosis.npz")
    a = np.load(d / "domain.npz")
    bad = diag["repair"]
    good = diag["protected"]
    pred = forward(d / "cap0.pt", bits(a["q"], 17).numpy(), 0) > 0
    changed = pred != (a["z"] > 0)
    assert not changed[(a["z"] > 0) == a["y"]].any()
    single = diag["flips"]
    mask = json.loads((d / "log.json").read_text())["caps"]["0"]
    safe = ~single[:, good].any(1)
    return {
        "seed": seed,
        "mask": mask,
        "cuts": mask.bit_count(),
        "singleBest": single[safe][:, bad].sum(1).max(initial=0),
        "jointTarget": changed[bad].sum(),
        "jointTotal": changed.sum(),
        "ids": " ".join(str(i) for i in a["q"][changed & bad]),
    }


if __name__ == "__main__":
    write("witnesses", [audit(s) for s in SEEDS])
