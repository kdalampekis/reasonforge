import copy
import json
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import torch
from acquire import fit
from torch import nn

from reasonforge.core import bits, digest
from reasonforge.data import truth, world
from reasonforge.discovery.search import edits, explain
from reasonforge.integration.factors import signals
from reasonforge.memory import atomic, lock
from reasonforge.probability import circuits as pc
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize


def deep(seed):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Linear(14, 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    )


def choices(masks, z, info):
    flips = z.argmax(1) != z[0].argmax()
    keep, minimal = explain(masks, flips, 14)
    # Independent proper-subset check, plus irredundance of the hitting set.
    bad = masks[flips]
    assert all(bad & keep)
    assert all(any((bad & (keep ^ (1 << i))) == 0) for i in range(14) if keep >> i & 1)
    assert set(minimal) == {int(v) for v in bad if sum((bad & v) == bad) == 1}
    small = np.isin(masks, minimal)
    hit = (masks & keep) != 0
    length = np.array([int(v).bit_count() for v in masks])
    f, a, m, p, u, c = info
    return (
        keep,
        minimal,
        {
            "random": 0 * f,
            "reason": hit.astype(float),
            "minimal": small.astype(float),
            "formal": f,
            "flip": c,
            "short": 4 * c - length,
            "margin": m,
            "prob": p,
            "uncertainty": u,
            "occlusion": a,
            "formal_margin": f + m,
            "prob_flip": c * 2 + p,
            "margin_small": m + 2 * small,
        },
    )


def investigate(x, y, train, ball, z, seed, historical):
    masks = edits(14, 3)
    info = signals(masks, z[ball], x, train, ball)
    ties = np.random.default_rng(seed).random(ball.shape)
    totals: dict = {}
    rows = []
    for i, b in enumerate(ball):
        source = int(b[0])
        if z[source].argmax() != y[source]:
            continue
        keep, minimal, ranks = choices(masks, z[b], info[i])
        valid = b % 256 == source % 256
        flip = z[b].argmax(1) != y[source]
        eligible = np.arange(len(b)) != 0
        selected = {}
        for filtered in (False, True):
            allowed = eligible & (valid if filtered else True)
            for name, score in ranks.items():
                top = allowed & (score == score[allowed].max())
                j = int(np.argmin(np.where(top, ties[i], np.inf)))
                key = name + ("_filtered" if filtered else "")
                selected[key] = j
                v = totals.setdefault(key, [0, 0, 0.0, 0])
                v[0] += int(valid[j] and flip[j])
                v[1] += int(valid[j])
                v[2] += float((valid & flip)[top].mean())
                v[3] += int(flip[j])
        if historical:
            for name, code in [("formal", "100000"), ("margin", "001000")]:
                assert selected[name] == historical[code][i][2]

        def witness(
            name, selected=selected, b=b, source=source, minimal=minimal, flip=flip
        ):
            j = selected[name]
            t = int(b[j])
            return {
                "target": t,
                "mask": int(masks[j]),
                "size": int(masks[j]).bit_count(),
                "source_changes": ((t ^ source) & 255).bit_count(),
                "minimal": int(masks[j]) in minimal,
                "flip": bool(flip[j]),
                "signed": int(z[t, y[source]] - z[t, 1 - y[source]]),
            }

        rows.append(
            {
                "source": source,
                "keep": keep,
                "minimal": minimal,
                "valid_minimal": int((np.isin(masks, minimal) & valid).sum()),
                "formal": witness("formal"),
                "margin": witness("margin"),
                "selected": selected,
            }
        )
    return {"rows": rows, "totals": totals}


def priors():
    # E1 and E2 indicate disagreement of each shortcut with truth. E3 is a nuisance bit.
    p = pc.bayes_network(
        [((), [Q(1, 4)]), ((0,), [Q(1, 5), Q(4, 5)]), ((1,), [Q(1, 3), Q(2, 3)])]
    )
    raw = [
        (1 if i & 1 else 3)
        * (4 if ((i >> 1) ^ i) & 1 == 0 else 1)
        * (2 if ((i >> 2) ^ (i >> 1)) & 1 == 0 else 1)
        for i in range(8)
    ]
    assert list(p.mass) == [Q(v, 60) for v in raw]
    pred = np.array([int(i & 3 != 0) for i in range(8)])
    sdd = pc.compile_sdd(pred)
    count = pc.weighted_model_count(sdd, [(3, 1), (1, 2), (1, 1)])
    assert count == sum(
        (1 if i & 1 else 3) * (2 if i & 2 else 1) for i in range(8) if pred[i]
    )
    ac = pc.compile_arithmetic_circuit(p)
    assert ac.evaluate({0: 1})[0] == Q(1, 4)
    return np.array(raw), {
        "mass": raw,
        "count": str(count),
        "reason": pc.probabilistic_reason(p, pred, 3, Q(9, 10)),
    }


def transfer(net, seed, x, y, train, out):
    raw = bits(14)
    idx = np.arange(len(y))
    split = world("D0").split[idx % 256]
    r = np.flatnonzero(split == "repair")
    dev = split == "dev"
    e1 = (raw[:, 8:11].sum(1) >= 2) != y
    e2 = (raw[:, 11:].sum(1) >= 2) != y
    code = e1.astype(int) + 2 * e2 + 4 * raw[:, 7]
    weights, evidence = priors()
    # Equal multiplicity of each majority code, conditional on the source.
    w = np.stack(
        [np.ones(len(y), int), 1 + 20 * (~e1 & ~e2), 1 + 20 * (e1 & e2), weights[code]]
    )
    tests = np.stack(
        [e1 & ~e2, ~e1 & e2, e1 == (raw[:, 6] != y), raw[:, 8:].sum(1) % 2 != y]
    )
    X = torch.Tensor(x)
    Y = torch.tensor(y)
    W = torch.Tensor(w[:, r])
    W /= W.sum(1, keepdim=True)
    parent = exact(x, quantize(net)).argmax(1)
    results = []
    for arm in [
        "parent",
        "continued",
        "uniform",
        "aligned",
        "bayes",
        "max",
        "preserve",
    ]:
        m = copy.deepcopy(net)
        opt = torch.optim.Adam(m.parameters(), lr=0.001)
        rng = np.random.default_rng(seed)
        curve = []
        for _ in range(0 if arm == "parent" else 60):
            b = rng.choice(train, 128)
            logits = m(X[b])
            loss = nn.functional.cross_entropy(logits, Y[b])
            risk = W @ nn.functional.cross_entropy(m(X[r]), Y[r], reduction="none")
            if arm == "preserve":
                good = parent[b] == y[b]
                loss = loss + 0.1 * nn.functional.mse_loss(
                    logits[good], net(X[b[good]]).detach()
                )
            if arm != "continued":
                loss = loss + (
                    risk[:3].max()
                    if arm in ("max", "preserve")
                    else risk[{"uniform": 0, "aligned": 1, "bayes": 3}[arm]]
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            curve.append(loss.item())
        checkpoint(m, out / f"{arm}.pt")
        pred = exact(x, quantize(m)).argmax(1)
        scores = [float((pred[dev & t] == y[dev & t]).mean()) for t in tests]
        results.append(
            {
                "arm": arm,
                "unseen": scores,
                "worst": min(scores),
                "aligned": float((pred[dev & ~e1 & ~e2] == y[dev & ~e1 & ~e2]).mean()),
                "lost": int((dev & (parent == y) & (pred != y)).sum()),
                "curve": curve,
            }
        )
    return {"evidence": evidence, "results": results}


def run(seed, out):
    tick = time.monotonic()
    root = Path(f"artifacts/acquire_v4/majority_{seed}")
    a = np.load(root / "inputs.npz")
    raw = bits(14)
    x = raw[:, a["perm"]]
    y = truth(raw)
    net = network(14, seed)
    assert (
        digest((root / "parent.pt").read_bytes())
        == json.loads((root / "done.json").read_text())["parent"]
    )
    net.load_state_dict(torch.load(root / "parent.pt", weights_only=True))
    old = {
        r["method"]: r["events"]
        for r in json.loads(Path(f"artifacts/factor_v5/{seed}/done.json").read_text())[
            "rows"
        ]
    }
    data = {}
    for key in ["archived", "deep"]:
        if key == "deep":
            net = deep(seed)
            data["curve"] = fit(
                net, torch.Tensor(x), torch.tensor(y), a["train"], [], seed, 300
            )
        z = exact(x, quantize(net))
        data[key] = investigate(
            x,
            y,
            a["train"],
            a["ball"][:16],
            z,
            seed,
            old if key == "archived" else None,
        )
    data["transfer"] = transfer(net, seed, x, y, a["train"], out)
    data["seconds"] = time.monotonic() - tick
    atomic(out / "done.json", data)
    print(
        seed,
        data["archived"]["totals"]["formal"],
        data["deep"]["totals"]["formal"],
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/value_v6")
    with lock(root):
        for seed in (11, 23, 37, 53, 71):
            out = root / str(seed)
            out.mkdir(exist_ok=True)
            if not (out / "done.json").exists():
                run(seed, out)
