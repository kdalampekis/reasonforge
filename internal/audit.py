"""Post-fit independent finite audit. No result goes back to training."""

import json

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as vec

from internal.domain import (
    CAPS,
    ROOT,
    SEEDS,
    bits,
    extract,
    net,
    replay,
    shortcut,
    target,
    write,
)
from internal.mechanism import envelope
from internal.train import expand
from regional.regions import laws
from transfer.verify import forward


def compression(m, X, y, T, x, owners, d):
    masks = []
    for t, j in zip(T, owners, strict=True):
        mask = int(np.bitwise_or.reduce(np.flatnonzero(t) ^ x[j])) ^ 255
        assert t.sum() == 1 << (8 - mask.bit_count())
        masks.append(mask)
    offsets = np.r_[0, np.bincount(owners, minlength=len(x)).cumsum()].astype("<u2")
    codes = np.array(masks, dtype="u1")
    (d / "terms.bin").write_bytes(offsets.tobytes() + codes.tobytes())
    raw = (d / "terms.bin").read_bytes()
    ends = np.frombuffer(raw, dtype="<u2", count=33).astype(int)
    lit = np.frombuffer(raw, dtype="u1", offset=66)
    delta = x[np.repeat(np.arange(32), np.diff(ends)), None] ^ np.arange(512)
    groups = (delta & (lit[:, None].astype(int) | 256)) == 0
    assert np.array_equal(T, groups)
    ids = np.where(groups)[1]
    unique, inv = np.unique(ids, return_inverse=True)

    def calculate(q, j):
        v = m(X[q]).flatten()
        b = torch.nn.functional.binary_cross_entropy_with_logits(
            v, torch.tensor(y[q], dtype=torch.double), reduction="none"
        )
        loss = b[j].mean()
        return (
            loss.item(),
            vec(torch.autograd.grad(loss, list(m.parameters()))).numpy(),
            v[j].detach().numpy() > 0,
        )

    l, g, p = calculate(ids, np.arange(len(ids)))
    ref, h, p2 = calculate(unique, inv)
    gap = np.max(abs(g - h))
    assert abs(l - ref) < 1e-10 and gap < 1e-10 and np.array_equal(p, p2)
    return {
        "terms": len(T),
        "bytes": len(raw),
        "packed": 32 * len(T) + 66,
        "explicit": 2 * len(ids) + 4 * (len(T) + 1) + 66,
        "occurrences": len(ids),
        "unique": len(unique),
        "loss": abs(l - ref),
        "gradient": gap,
        "relative": (512 + len(unique)) / (512 + len(ids)),
    }


def mechanism(a, dom):
    t = dom["terms"]
    owners = dom["owners"]
    R = dom["R"]
    z = dom["z"]
    err = (z > 0) != dom["y"]
    protect = a["protected"]
    bad = a["repair"]
    change = a["flips"]
    fix = change[:, bad].sum(1)
    cost = change[:, protect].sum(1)
    mixed = (t & err).any(1) & (t & ~err).any(1)
    profiles = a["fix"][:, : len(t)] > 0
    both = (a["damage"][:, : len(t)] > 0) & profiles
    diffs = []
    for j in range(len(R)):
        group = profiles[:, (owners == j) & mixed].T
        for i in range(len(group)):
            diffs.extend((group[i + 1 :] != group[i]).any(1).tolist())
    delta = np.abs(a["activation"][bad].mean(0) - a["activation"][protect].mean(0))
    top = delta.argmax()
    groups = a["groups"]

    def conflict(v):
        active = v[(v[:, 0] > 0) & (v[:, 1] > 0) & np.isfinite(v[:, 4])]
        return np.mean(active[:, 4] < 0) if len(active) else np.nan

    def cos(v):
        return np.nanmean(v[:, 2]) if np.isfinite(v[:, 2]).any() else np.nan

    return {
        "bad": bad.sum(),
        "good": protect.sum(),
        "mixed": mixed.sum(),
        "pairs": len(diffs),
        "different": sum(diffs),
        "shared": both.sum(),
        "affected": profiles.sum(),
        "fixOnly": ((fix > 0) & (cost == 0)).sum(),
        "beneficial": (fix > 0).sum(),
        "coupled": ((fix > 0) & (cost > 0)).sum(),
        "topFix": fix[top],
        "topDamage": cost[top],
        "selectedFix": fix[a["picks"]].mean(),
        "selectedDamage": cost[a["picks"]].mean(),
        "overlap": len(set(a["picks"]) & set(a["ordinary"])),
        "first": a["layers"][0, 2],
        "second": a["layers"][1, 2],
        "head": a["layers"][2, 2],
        "neuron": cos(a["neurons"][32:48]),
        "termConflict": conflict(groups[: len(t)]),
        "regionConflict": conflict(groups[len(t) : len(t) + 32]),
        "contrastConflict": conflict(groups[-32:]),
    }


def audit(seed):
    d = ROOT / str(seed)
    meta = json.loads((d / "log.json").read_text())
    a = np.load(d / "domain.npz")
    X = bits(a["q"], 17)
    y = a["y"]
    x = a["x"]
    q = a["q"] + 512
    V = bits(q, 17)
    assert not np.intersect1d(q >> 8, a["q"] >> 8).size
    truth = target(9101 if seed < 10109 else 9106, q)
    clean = laws(q, truth, shortcut(3, q))[0]
    err = (a["z"] > 0) != y
    F = np.load(d / "frontier.npz")
    C = F["corrected"]
    D = F["damaged"]
    state = torch.load(d / "parent.pt", weights_only=True)
    w = state["4.weight"].numpy()[0]
    b = state["4.bias"].item()
    for i in range(0, len(C), 2048):
        keep = (np.arange(i, i + 2048)[:, None] >> np.arange(16) & 1) == 0
        bad = ((keep * w) @ a["h"].T + b > 0) != y
        assert np.array_equal((~bad[:, err]).sum(1), C[i : i + 2048])
        assert np.array_equal(bad[:, ~err].sum(1), D[i : i + 2048])
    points = []

    def record(family, c, dmg, which):
        return {
            "seed": seed,
            "family": family,
            "C": c,
            "D": dmg,
            "correction": 100 * c / err.sum(),
            "damage": 100 * dmg / (~err).sum(),
            "representative": which,
        }

    for c, dmg in meta["frontier"]:
        assert not np.any((C >= c) & (D <= dmg) & ((C > c) | (D < dmg)))
        points.append(
            record("ablation", c, dmg, int(np.flatnonzero((C == c) & (D == dmg))[0]))
        )
    for cap in CAPS:
        j = meta["caps"][str(cap)]
        ok = D <= int(cap * (~err).sum())
        assert ok[j] and C[j] == C[ok].max()
    diag = np.load(d / "diagnosis.npz")
    m = net(17, 0)
    m.load_state_dict(state)
    metrics = dict(
        seed=seed,
        closest=F["smallestAbs"].item(),
        **compression(m, X, y, a["terms"], x, a["owners"], d),
        **mechanism(diag, a),
    )
    rows = []
    outputs = {"q": q, "truth": truth}
    for name in ["parent", *meta["runs"], *["cap" + str(c) for c in CAPS]]:
        path = d / f"{name}.pt"
        m = net(17, 0)
        if name == "expand":
            m = expand(m, seed)
        m.load_state_dict(torch.load(path, weights_only=True))
        z, _ = replay(m, X)
        t, _ = replay(m, V)
        outputs[name] = t
        assert np.array_equal(forward(path, X.numpy(), 0) > 0, z > 0)
        extract(x, z)
        wrong = (z > 0) != y
        c = (err & ~wrong).sum()
        dmg = (~err & wrong).sum()
        if name.startswith("cap"):
            code = meta["caps"][name[3:]]
            assert c == C[code] and dmg == D[code]
        history = meta["runs"].get(name, {})
        relapse = 0
        if history:
            hist = np.load(d / f"{name}.npy")
            assert np.array_equal(hist[-1], z)
            path_errors = np.vstack([err, (hist > 0) != y])
            relapse = (
                np.logical_or.accumulate(path_errors)[:-1]
                & ~path_errors[:-1]
                & path_errors[1:]
            ).sum()
        ok = (t > 0) == truth
        rows.append(
            {
                "seed": seed,
                "arm": name,
                "C": c,
                "D": dmg,
                "correction": 100 * c / err.sum(),
                "damage": 100 * dmg / (~err).sum(),
                "shift": 100 * ok.mean(),
                "clean": 100 * (ok @ clean),
                "correctRegions": (~(a["R"] & wrong).any(1)).sum(),
                "relapse": relapse,
                "changed": history.get(
                    "changed", int(code).bit_count() if name.startswith("cap") else 0
                ),
                "total": history.get("total", sum(v.numel() for v in state.values())),
                "norm": history.get("norm", 0),
                "cpu": history.get("cpu", 0),
            }
        )
    cf = np.array([r["C"] for r in rows])
    df = np.array([r["D"] for r in rows])
    for c, dmg in envelope(cf, df):
        points.append(
            record(
                "observed",
                c,
                dmg,
                next(r["arm"] for r in rows if r["C"] == c and r["D"] == dmg),
            )
        )
    np.savez(d / "evaluation.npz", **outputs)
    return rows, points, metrics


if __name__ == "__main__":
    assert (ROOT / "done").exists()
    panels = [audit(s) for s in SEEDS]
    write("cells", [r for rows, _, _ in panels for r in rows])
    write("frontiers", [r for _, rows, _ in panels for r in rows])
    write("diagnostics", [r for _, _, r in panels])
