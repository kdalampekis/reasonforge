"""Regenerate lost group metadata and prove agreement with every saved shuffle fit."""

import json
from pathlib import Path

import numpy as np
import torch

from transfer.engine import bits, lossfn, net, tensorize


def recover(d, dest):
    seed, t, arch = map(int, d.name.split("-"))
    rng = np.random.Generator(np.random.PCG64(seed * 100 + 2 * t + arch))
    a = dict(np.load(d / "inputs.npz"))
    x = a["x"]
    y = a["y"]
    bins = []
    for i, r, bad, _ in json.loads((d / "evidence.json").read_text())["terms"]:
        if not bad:
            h = x[i]
            bins.append(
                [
                    j
                    for j in range(h // 256 * 256, h // 256 * 256 + 256)
                    if (h ^ j) & r == 0
                ]
            )
    for label in [0, 1]:
        ix = [i for i, b in enumerate(bins) if y[b[0]] == label]
        stream = iter(rng.permutation([v for i in ix for v in bins[i]]).tolist())
        for i in ix:
            bins[i] = [next(stream) for _ in bins[i]]
    m = net(16, arch)
    m.load_state_dict(torch.load(d / "parent.pt", weights_only=True))
    opt = torch.optim.Adam(m.parameters(), lr=0.003)
    links = [tensorize([np.array(b) for b in bins])]
    X = bits(a["ids"], 16)
    Y = torch.tensor(y, dtype=torch.float64)
    for val in json.loads((d / "logs.json").read_text())["shuffle"]:
        opt.zero_grad()
        obj = lossfn(m, X, Y, x, None, a["interact"], links, "legit")
        assert obj.item() == val
        obj.backward()
        opt.step()
    old = torch.load(d / "shuffle.pt", weights_only=True)
    assert all(torch.equal(old[k], v) for k, v in m.state_dict().items())
    (dest / (d.name + ".json")).write_text(json.dumps(bins))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dest = Path("artifacts/transfer/restored")
    dest.mkdir()
    for d in sorted(Path("artifacts/transfer/ind1").iterdir()):
        recover(d, dest)
    print("replayed", len(list(dest.iterdir())), "shuffle histories and checkpoints")
