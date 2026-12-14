"""Hash all primary evidence and repeat one full synthetic cell in isolation."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from internal.domain import OUT, ROOT
from internal.train import fit


def entries():
    for src in [ROOT, ROOT.parent / "lr05_vision", ROOT.parent / "lr05_supplement"]:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                yield hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p) + "\n"


def repeat():
    with tempfile.TemporaryDirectory() as temp:
        d = Path(temp) / "10101"
        fit(d, 10101)
        ref = ROOT / "10101"
        for p in d.glob("*.pt"):
            saved = torch.load(ref / p.name, weights_only=True)
            m = torch.load(p, weights_only=True)
            assert saved.keys() == m.keys() and all(
                torch.equal(v, saved[k]) for k, v in m.items()
            )
        for p in d.glob("*.npz"):
            with np.load(ref / p.name) as a, np.load(p) as b:
                assert a.files == b.files
                for k in a.files:
                    assert np.array_equal(a[k], b[k], equal_nan=True)
        old = json.loads((ref / "log.json").read_text())
        new = json.loads((d / "log.json").read_text())
        assert old["frontier"] == new["frontier"] and old["caps"] == new["caps"]
        for k, v in new["runs"].items():
            assert v["loss"] == old["runs"][k]["loss"]
        print(len(list(d.glob("*.pt"))), "states repeated")


if __name__ == "__main__":
    record = OUT / "raw.sha256"
    if sys.argv[1:] == ["--record"]:
        with record.open("x") as stream:
            stream.writelines(entries())
    assert record.read_text() == "".join(entries())
    repeat()
