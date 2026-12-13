import numpy as np
from depth_boolean import ROOT, sums
from iteration_audit import read
from minimality import source
from value_study import priors

from reasonforge.core import bits
from reasonforge.memory import atomic
from reasonforge.solver import exact
from reasonforge.training import quantize


def supported(j, p, y, w):
    ids = np.arange(len(p))
    weights = np.stack([w, w * (p != p[j]), w * (y != y[j])])
    mass, err, wrong = sums(weights[:, :, ids ^ j].copy())
    valid = np.flatnonzero(
        ((mass > 0) & (20 * err <= mass) & (20 * wrong <= mass)).all(0)
    )
    if not len(valid):
        return {"status": "INFEASIBLE"}
    r = min(map(int, valid), key=int.bit_count)
    a, b, c = weights[:, :, ((ids ^ j) & r) == 0].sum(2)
    assert np.all((a > 0) & (a >= 20 * b) & (a >= 20 * c))
    return {
        "status": "FEASIBLE",
        "mask": r,
        "count": len(valid),
        "totals": a.tolist(),
        "errors": b.tolist(),
        "wrong": c.tolist(),
    }


if __name__ == "__main__":
    x = bits(14)
    y = (x[:, 0] & x[:, 1]) | (x[:, 2] & x[:, 3])
    a = (x[:, 8:11].sum(1) >= 2) != y
    b = (x[:, 11:].sum(1) >= 2) != y
    w = np.stack(
        [
            priors()[0][a.astype(int) + 2 * b + 4 * x[:, 7]],
            np.ones(len(x), int),
            1 + 20 * (a & b),
            a & b,
        ]
    )
    data = []
    cache = {}
    for row in read(ROOT / "certificates.json"):
        key = row["seed"], row["arch"]
        if key not in cache:
            info, net, _ = source(*key)
            cache[key] = exact(x[:, info["perm"]], quantize(net)).argmax(1)
        r = supported(row["source"], cache[key], y, w)
        assert row["criteria"]["joint"]["unsupported"] or r["status"] == "FEASIBLE"
        data.append({"seed": key[0], "arch": key[1], "source": row["source"], **r})
    atomic(ROOT / "support.json", data)
