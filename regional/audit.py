"""Post-fit enumeration. No rankings or weight changes use held-out data."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from regional.train import (
    BUDGETS,
    LOOP,
    ROOT,
    SEEDS,
    bits,
    decompose,
    extract,
    laws,
    net,
    problem,
    rank,
    replay,
    risk_plans,
    shortcut,
    target,
)

OUT = Path("regional")


def write(name, rows):
    with (OUT / f"{name}.csv").open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cell(seed):
    d = ROOT / str(seed)
    q, x, y, env = problem(seed)
    m = net(17, 0)
    X = bits(q, 17)
    ids = q + 512
    assert not set(ids >> 8) & set(q >> 8)
    truth = target(seed, ids)
    s = shortcut(3, ids)
    law = laws(ids, truth, s)
    test = bits(ids, 17)
    logs = json.loads((d / "log.json").read_text())

    def load(k):
        m.load_state_dict(torch.load(d / f"{k}.pt", weights_only=True))
        return replay(m, X)[0], replay(m, test)[0]

    z, _ = load("parent")
    masks = extract(x, z)
    terms, _owners, R, N = masks
    p = z > 0
    good, bad, _ = decompose(R, p, y)
    protect = good.any(0)
    repair = bad.any(0)
    plans, est, risk = risk_plans(x, R, p != y, z, env, seed)
    orders = rank(x, z, masks, seed)
    outputs = {"ids": ids, "truth": truth}
    records = []
    census = []
    riskrows = []
    with np.load(d / "domain.npz") as src:
        for k, v in {
            **orders,
            "terms": terms,
            "complete_masks": R,
            "contrast_masks": N,
        }.items():
            assert np.array_equal(src[k], v)
    for i, mask in enumerate(R):
        riskrows.append(
            {
                "seed": seed,
                "anchor": i,
                "size": mask.sum(),
                "bad": bad[i].sum(),
                "mass": est[mask].sum(),
                "estimated": est[bad[i]].sum(),
                "clean": risk[i, 0],
                "uniform": risk[i, 1],
                "reverse": risk[i, 2],
            }
        )

    def count(key, obs):
        for name, matrix in [("S", terms), ("R", R)]:
            a, b, u = decompose(matrix, p, obs)
            assert np.array_equal(a.astype(int) + b + u, matrix)
            for j, (g, h, l) in enumerate(
                zip(a.sum(1), b.sum(1), u.sum(1), strict=True)
            ):
                census.append(
                    {
                        "seed": seed,
                        "plan": key,
                        "kind": name,
                        "index": j,
                        "good": g,
                        "bad": h,
                        "unknown": l,
                    }
                )

    count("full", y)
    count("initial", np.where(np.isin(np.arange(512), x), y, -1))
    idx = np.arange(512)
    u = x[:, None] ^ (16 * np.arange(16))
    opp = np.array([x[np.flatnonzero(y[x] != y[i])[0]] for i in x])

    def edges(v):
        return v[:, None] != v[idx[:, None] ^ np.array([16, 32, 64, 128])]

    def consume(k, arm, r):
        v, t = load(k)
        outputs[k] = t
        outputs["train_" + k] = v
        tr = v > 0
        tt = t > 0
        f = extract(x, v)
        ok = tt == truth
        item = logs.get(k, {})
        c = np.array(item.get("rows", []), int)
        label = 480
        if arm in orders:
            assert np.array_equal(c, orders[arm][:r])
            obs = np.full(512, -1)
            obs[x] = y[x]
            obs[c] = y[c]
            count(k, obs)
            label = r
        if k in plans:
            assert np.array_equal(c, np.flatnonzero(bad[plans[k]].any(0)))
        loss = (tr != y) & protect
        if arm in ("hard", "combined", "budget"):
            assert loss.sum() <= int(protect.sum() * (0 if arm == "hard" else 0.02))
        agree = (tr[u] == tr[x, None]).all(1)
        opposite = tr[x] != tr[opp]
        pos = y[x] == 1
        closed = (~(bad & (tr != y)).any(1)) & bad.any(1)
        records.append(
            {
                "seed": seed,
                "arm": arm,
                "r": r,
                "shift": 100 * ok.mean(),
                "clean": 100 * (law[0] @ ok),
                "reverse": 100 * (law[2] @ ok),
                "worst": 100
                * min(
                    ok[(s == i) & (truth == j)].mean() for i in (0, 1) for j in (0, 1)
                ),
                "protected": protect.sum(),
                "lost": loss.sum(),
                "target": repair.sum(),
                "fixed": (repair & (tr == y)).sum(),
                "offTarget": (~protect & (p == y) & (tr != y)).sum(),
                "outside": ((p != y) & ~repair).sum(),
                "fragments": bad.any(1).sum(),
                "whole": closed.sum(),
                "fullyCorrect": (~(R & (tr != y)).any(1)).sum(),
                "terms": len(f[0]),
                "changed": ((f[2] != R).any(1) | (tr[x] != p[x])).sum(),
                "pair": opposite.sum(),
                "invariant": agree.sum(),
                "conditional": agree[x % 2 == 1].sum(),
                "higher": (agree & opposite & pos).sum(),
                "positive": pos.sum(),
                "queried": label,
                "rows": len(c),
                "errors": (p[c] != y[c]).sum(),
                "mass": est[c].sum(),
                "coverage": repair[c].sum(),
                "cpu": item.get("cpu", 0),
                "fraction": item.get("step", 1),
                "checks": item.get("checks", 0),
                "activated": item.get("activated", 0),
            }
        )
        return ~ok, edges(tt), tr != y

    base = consume("parent", "parent", 0)

    def zero():
        records[-1].update(
            corrected=0,
            first=0,
            again=0,
            atRisk=0,
            unique=0,
            returnedEdges=0,
            persistEdges=0,
            trainAgain=0,
        )

    zero()
    done = set()
    for arm in LOOP:
        old, e, oldtrain = base
        seen, seen_e, seen_t = base
        recurrent = np.zeros(512, bool)
        for r in range(1, 11):
            key = arm + str(r)
            done.add(key)
            err, now, train = consume(key, arm, r)
            at = seen & ~old
            recurrent |= at & err
            records[-1].update(
                corrected=(old & ~err).sum(),
                first=(err & ~seen).sum(),
                again=(at & err).sum(),
                atRisk=at.sum(),
                unique=recurrent.sum(),
                returnedEdges=(now & ~e & seen_e).sum(),
                persistEdges=(now & base[1]).sum(),
                trainAgain=(train & ~oldtrain & seen_t).sum(),
            )
            seen, seen_e, seen_t = seen | err, seen_e | now, seen_t | train
            old, e, oldtrain = err, now, train
    for arm in orders:
        for n in BUDGETS:
            key = arm + str(n)
            done.add(key)
            consume(key, arm, n)
            zero()
    for k in logs:
        if k not in done and k != "initial":
            consume(k, k, 1)
            zero()
    np.savez(d / "audit.npz", **outputs)
    return records, census, riskrows


if __name__ == "__main__":
    assert (ROOT / "done").exists()
    assert all((ROOT / str(s) / "log.json").exists() for s in SEEDS)
    results = [cell(s) for s in SEEDS]
    for j, k in enumerate(["cells", "census", "risk"]):
        write(k, [r for entry in results for r in entry[j]])
