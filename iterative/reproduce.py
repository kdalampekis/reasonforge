"""Verify frozen evidence and repeat one block cell from initialization."""

import hashlib
import json
import tempfile
from pathlib import Path

import torch

from iterative.audit import OUT
from iterative.train import ROOT, fit


def manifest():
    return "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n"
        for p in sorted(ROOT.rglob("*"))
        if p.is_file()
    )


def replay_cell():
    old = ROOT / "6117-0-0"
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "check"
        fit(d, 6117, 0, 0)

        def read(path):
            data = json.loads((path / "history.json").read_text())
            for k, v in data.items():
                if k != "parent":
                    for col in ["query", "explain", "select", "train"]:
                        v.pop(col)
            return data

        assert read(old) == read(d)
        files = list(old.glob("*.pt"))
        assert len(files) == 37
        for file in files:
            v = torch.load(file, weights_only=True)
            w = torch.load(d / file.name, weights_only=True)
            assert set(v) == set(w) and all(torch.equal(v[k], w[k]) for k in v)
    print("37 state dictionaries, decisions, reasons, batches and losses matched")


if __name__ == "__main__":
    assert manifest() == (OUT / "raw.sha256").read_text()
    replay_cell()
