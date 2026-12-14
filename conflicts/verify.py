import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from conflicts.analysis import read
from conflicts.exact import masks
from conflicts.route import HIDDEN, LOCAL, H, X, net
from openworld.world import ROOT


def main():
    out = Path("conflicts")
    files = sorted(
        [
            *LOCAL.glob("*/*"),
            *out.glob("*.csv"),
            out / "proofs.json",
            *ROOT.glob("*/*.npz"),
        ]
    )
    digest = "".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f) + "\n" for f in files
    )
    dest = out / "manifest.sha256"
    if "--record" not in sys.argv:
        assert dest.read_text() == digest
    archive = json.loads((out / "proofs.json").read_text())
    assert len(archive) == 900
    for key, b in archive.items():
        with np.load(ROOT / (key + ".npz")) as f:
            assert b["u"] == f["u"].tolist() and b["labels"] == f["labels"].tolist()
            e = masks(H[:, f["u"]] != f["labels"])
            for r in b["mcs"]:
                assert b["alternatives"][str(r)] == np.flatnonzero(e == r).tolist()
                assert not ((e != r) & ((e & r) == e)).any()
            for m in b["mus"]:
                assert np.all(m & e)
                for i in range(16):
                    if m >> i & 1:
                        assert ((e & m) == 1 << i).any()
    r = read("routing")
    s = read("students")
    for path in LOCAL.iterdir():
        seed, src = path.name.split("-")
        with np.load(path / "audit.npz") as f:
            assert not set(f["test"]) & set(f["pool"])
            assert set(f["u"]) <= set(f["pool"])
            for method in ["parent", "all", "distance"]:
                parent = method == "parent"
                sensor = (
                    not parent
                    and r.choice[
                        (r.seed == int(seed)) & (r.source == src) & (r.method == method)
                    ][0]
                    == "sensor"
                )
                m = net(0)
                m.load_state_dict(
                    torch.load(path / (method + ".pt"), weights_only=True)
                )
                pred = m(X if sensor else HIDDEN).detach().numpy().flatten() > 0
                if parent:
                    assert np.array_equal(f["p"], pred)
                else:
                    assert (pred[f["test"]] != f["truth"][f["test"]]).mean() == s.error[
                        (s.seed == int(seed)) & (s.source == src) & (s.method == method)
                    ][0]
    if "--record" in sys.argv:
        with dest.open("x") as file:
            file.write(digest)
    print(len(files), "verified")


if __name__ == "__main__":
    main()
