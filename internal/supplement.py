"""Exploratory resource audit, isolated from the original screen."""

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as vec

from internal.domain import ROOT, SEEDS, bits, net, replay, target, update, write
from regional.regions import rank


def run(seed, root):
    src = ROOT / str(seed)
    d = root / str(seed)
    d.mkdir()
    a = np.load(src / "domain.npz")
    x = a["x"]
    X = bits(a["q"], 17)
    z = a["z"]
    m = net(17, 0)
    parent = torch.load(src / "parent.pt", weights_only=True)
    masks = (a["terms"], a["owners"], a["R"], a["N"])
    orders = rank(x, z, masks, seed)

    def charge(ids):
        return a["y"][ids]

    log = {}
    for arm in ["uniform", "contrast", "diverse", "margin"]:
        for n in (16, 32):
            j = orders[arm][:n]
            assert len(np.unique(np.r_[x, j])) == 32 + n
            obs = np.full(512, -1)
            obs[x] = charge(x)
            obs[j] = charge(j)
            m.load_state_dict(parent)
            loss = update(m, X, torch.tensor(obs, dtype=torch.double), x, j, 30, 0.003)
            k = arm + str(n)
            log[k] = loss
            log[k + "IDs"] = j
            torch.save(m.state_dict(), d / f"{k}.pt")
    raw = (src / "terms.bin").read_bytes()
    ends = np.frombuffer(raw, dtype="<u2", count=33).astype(int)
    mask = np.frombuffer(raw, dtype="u1", offset=66)
    delta = x[np.repeat(np.arange(32), np.diff(ends)), None] ^ np.arange(512)
    ids = np.where((delta & (mask[:, None].astype(int) | 256)) == 0)[1]
    assert np.array_equal(ids, np.where(a["terms"])[1])
    unique, inv = np.unique(ids, return_inverse=True)
    outcomes = []
    for k, index, j in [
        ("explicit", ids, np.arange(len(ids))),
        ("cached", unique, inv),
    ]:
        m.load_state_dict(parent)
        opt = torch.optim.Adam(m.parameters(), lr=0.003)
        y = torch.tensor(charge(index), dtype=torch.double)
        losses = []
        for _ in range(5):
            opt.zero_grad()
            v = m(X[index]).flatten()
            b = torch.nn.functional.binary_cross_entropy_with_logits(
                v, y, reduction="none"
            )
            loss = b[j].mean()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        torch.save(m.state_dict(), d / f"{k}.pt")
        log[k] = losses
        outcomes.append(
            (
                replay(m, X)[0] > 0,
                vec(m.parameters()).detach().numpy(),
                np.array(losses),
            )
        )
    np.savez(d / "log.npz", **log)
    gap = [
        abs(u.astype(float) - v.astype(float)) for u, v in zip(*outcomes, strict=True)
    ]
    return {
        "seed": seed,
        "different": gap[0].sum(),
        "maximumWeight": gap[1].max(),
        "maximumLoss": gap[2].max(),
        "explicit": 1024 + 5 * len(ids),
        "cached": 1024 + 5 * len(unique),
    }


def audit(seed, root):
    a = np.load(ROOT / str(seed) / "domain.npz")
    X = bits(a["q"], 17)
    V = bits(a["q"] + 512, 17)
    truth = target(9101 if seed < 10109 else 9106, a["q"] + 512)
    err = (a["z"] > 0) != a["y"]
    rows = []
    m = net(17, 0)
    for file in sorted((root / str(seed)).glob("*.pt")):
        m.load_state_dict(torch.load(file, weights_only=True))
        wrong = (replay(m, X)[0] > 0) != a["y"]
        ok = (replay(m, V)[0] > 0) == truth
        rows.append(
            {
                "seed": seed,
                "arm": file.stem,
                "correction": 100 * (~wrong[err]).mean(),
                "damage": 100 * wrong[~err].mean(),
                "shift": 100 * ok.mean(),
            }
        )
    return rows


if __name__ == "__main__":
    root = ROOT.parent / "lr05_supplement"
    root.mkdir()
    write("compressed", [run(s, root) for s in SEEDS])
    write("limited", [r for s in SEEDS for r in audit(s, root)])
