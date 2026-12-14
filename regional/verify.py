"""Independent archive checks, no audit data used for fitting."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from regional.summarize import LIMITED, OUT
from regional.train import BUDGETS, ROOT, SEEDS, bits, extract, net, update
from transfer.verify import forward


def manifest():
    for root in sorted(ROOT.parent.glob("lr04*")):
        for p in sorted(root.rglob("*")):
            if p.is_file():
                yield hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p) + "\n"


def check(seed):
    d = ROOT / str(seed)
    domain = np.load(d / "domain.npz")
    records = np.load(d / "audit.npz")
    x = domain["x"]
    train = bits(domain["q"], 17)
    y = domain["y"]
    files = sorted(d.glob("*.pt"))
    assert len(files) == 157
    parent = torch.load(d / "parent.pt", weights_only=True)
    if seed == 9101:
        for root in ["lr04_presave", "lr04_presave2"]:
            state = torch.load(
                Path("artifacts") / root / str(seed) / "parent.pt", weights_only=True
            )
            assert all(torch.equal(parent[k], v) for k, v in state.items())
    for file in files:
        for key, X in [("train_", train), ("", bits(records["ids"], 17))]:
            v = forward(file, X.numpy(), 0)
            assert np.array_equal(v > 0, records[key + file.stem] > 0)
    if seed in (9101, 9106):
        m = net(17, 0)
        logs = json.loads((d / "log.json").read_text())
        for a in LIMITED:
            for n in BUDGETS:
                c = domain[a][:n]
                m.load_state_dict(parent)
                masked = np.full(512, 99.0)
                masked[x] = y[x]
                masked[c] = y[c]
                losses = update(m, train, torch.tensor(masked), x, c, 30, 0.003)
                assert losses == logs[a + str(n)]["loss"]
                state = torch.load(d / f"{a}{n}.pt", weights_only=True)
                assert all(torch.equal(v, state[k]) for k, v in m.state_dict().items())
    # Finite decisions for matched controls.
    for pt in (ROOT.parent / "lr04_matched" / str(seed)).glob("*.pt"):
        v = forward(pt, train.numpy(), 0)
        extract(x, v)


if __name__ == "__main__":
    for s in SEEDS:
        check(s)
    f = OUT / "raw.sha256"
    if sys.argv[1:] == ["--record"]:
        with f.open("x") as stream:
            stream.writelines(manifest())
    assert f.read_text() == "".join(manifest())
    print("Verified all states and 60 masked replays")
