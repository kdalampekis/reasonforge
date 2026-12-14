"""Algebraic audit on original pilot checkpoints without updating any artifact."""

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as vec

from iterative.audit import Path, save
from transfer.engine import bits, families, lossfn, net, shuffle_bins, tensorize


def check(d):
    seed, t, arch = map(int, d.name.split("-"))
    a = np.load(d / "inputs.npz")
    m = net(11, arch)
    m.load_state_dict(torch.load(d / "parent.pt", weights_only=True))
    X = bits(a["ids"], 11)
    y = a["y"]
    Y = torch.tensor(y, dtype=torch.double)
    x = a["x"]
    z = m(X).flatten()
    b = torch.nn.functional.softplus((1 - 2 * Y) * z)
    nested = []
    legit = []
    for i, (s, _) in zip(x, families(a["z"], x), strict=True):
        per = []
        for k in s:
            j = i ^ (np.arange(256)[np.arange(256) & k == 0])
            per.append(b[j].mean())
            if np.all(y[j] == (a["z"][i] > 0)):
                legit.append(j)
        nested.append(torch.stack(per).mean())

    def delta(u, v):
        grad = vec(torch.autograd.grad(u - v, list(m.parameters()), retain_graph=True))
        return abs((u - v).item()), float(grad.abs().max())

    def objective(mode, groups):
        return lossfn(
            m,
            X,
            Y,
            x,
            torch.tensor(a["region"]),
            None if mode == "weight" else a["interact"],
            [tensorize(groups)],
            mode,
        )

    point = objective("points", [])
    w = np.bincount(a["interact"].flatten(), minlength=len(y)) / a["interact"].size
    lp, gp = delta(point, (b[x].mean() + b @ torch.tensor(w)) / 2)
    lr, gr = delta(
        objective("weight", []), (b[x].mean() + torch.stack(nested).mean()) / 2
    )
    assert max(lp, gp, lr, gr) < 1e-10
    lg, gg = delta(
        objective("legit", legit), objective("legit", shuffle_bins(legit, y, seed))
    )
    return {
        "seed": seed,
        "task": t,
        "arch": arch,
        "pointLoss": lp,
        "pointGrad": gp,
        "regionLoss": lr,
        "regionGrad": gr,
        "maxLoss": lg,
        "maxGrad": gg,
        "groups": len(legit),
    }


if __name__ == "__main__":
    save(
        "equivalence",
        [check(d) for d in sorted(Path("artifacts/transfer/p1").iterdir())],
    )
