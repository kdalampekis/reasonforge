import csv
import json
from itertools import product

import numpy as np
import torch

from learning.formal import reasons
from realworld.base import PAIRS, SEEDS, dataset, measure, raw, standard
from realworld.data import O, R
from realworld.feedback import LUT, code


def save(name, rows):
    with (O / (name + ".csv")).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def boot(pair, g):
    # Seed by source arrays. Paired across methods and all variants.
    rng = np.random.default_rng(181818)
    n, _k = pair[0].shape
    sets = [np.flatnonzero(g == i) for i in np.unique(g)]

    def metric(x):
        return np.min([x[:, ix].mean(1) for ix in sets], axis=0)

    diff = metric(pair[0]) - metric(pair[1])
    out: list = []
    for _ in range(40):
        samples = rng.integers(n, size=(50, n))
        values = []
        for ix in sets:
            count = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), size=50)
            values.append([((v[:, ix] @ count.T) / len(ix)).T for v in pair])
        a, b = np.min(values, axis=0)
        out.extend(np.take_along_axis(a - b, samples, 1).mean(1))
    test = np.array(list(product([-1, 1], repeat=n))) @ diff
    return {
        "delta": diff.mean(),
        "lo": np.percentile(out, 2.5),
        "hi": np.percentile(out, 97.5),
        "p": float(np.mean(abs(test) >= abs(diff.sum()) - 1e-12)),
        "wins": sum(diff > 0),
        "ties": sum(diff == 0),
        "losses": sum(diff < 0),
    }


def analyze():
    rows = []
    runs = []
    stats = []
    for t, a in PAIRS:
        print(t, a, flush=True)
        d, _ = dataset(t, a)
        test = standard(raw(t, a, "test"), d.mu)
        with np.load(R / f"{t}-test/test.npz") as f:
            g = f["g"]
        y = test.y
        labels = test.labels
        pairs: dict = {}
        natural: dict = {}
        for seed in SEEDS:
            branches = torch.load(R / f"{t}-{a}/branches-{seed}.pt", weights_only=True)
            for name, (heads, trace) in branches.items():
                regime, arm = name.split("-")
                wrong = None
                prev = None
                solved = torch.zeros_like(y, dtype=torch.bool)
                for j, h in enumerate(heads):
                    logits = test.x @ h
                    pred = logits.argmax(-1)
                    right = pred == y
                    if wrong is None:
                        wrong = ~right
                    z = (test.v[:, :, :4] @ h).argmax(-1)
                    mask = code(z)
                    if prev is None:
                        prev = mask
                    good = z == labels[:, None, None]
                    shift = good[:, :, 3].float().mean(1)
                    env = good[torch.arange(len(labels)), 1 - labels % 2, 3]
                    risk = LUT[mask, 3, 0]
                    groups = [
                        right[g == k].float().mean().item() if t == "waterbirds" else ""
                        for k in range(4)
                    ]
                    row = dict(
                        task=t,
                        arch=a,
                        regime=regime,
                        arm=arm,
                        seed=seed,
                        round=j,
                        **measure(logits, y),
                        clean=right[test.clean].float().mean().item(),
                        shift=shift.mean().item(),
                        reversed=env.float().mean().item(),
                        worst=min(groups),
                        groupMean=float(np.mean(np.array(groups, float)))
                        if t == "waterbirds"
                        else "",
                        **{"g" + str(k): v for k, v in enumerate(groups)},
                        depend=(mask != 15).float().mean().item(),
                        coverage=good.all(2).float().mean().item(),
                        risk=risk.mean().item(),
                        corrections=int((wrong & right).sum()),
                        regressions=int((~wrong & ~right).sum()),
                        recurring=int((solved & ~wrong & ~right).sum()),
                        migration=int(((prev == 15) & (mask != 15)).sum()),
                        changed=int((prev != mask).sum()),
                    )
                    rows.append(row)
                    prev = mask
                    solved |= wrong & right
                    wrong = ~right
                runs.append(
                    dict(
                        **row,
                        seconds=sum(v["seconds"] for v in trace),
                        newLabels=0 if arm in ["dro", "balanced"] else 320,
                        groupLabels=len(d.keep) if arm in ["dro", "balanced"] else 0,
                        steps=20,
                        proposals=100 if trace[0]["scores"] else 20,
                        switch=sum(
                            int(
                                np.argmax(v["scores"], axis=0)[1]
                                != np.argmax(v["scores"], axis=0)[3]
                            )
                            for v in trace
                            if v["scores"]
                        ),
                    )
                )
                if a == "resnet" and t in ["pets", "waterbirds"] and regime == "A":
                    pairs.setdefault(arm, []).append(
                        (shift if t == "pets" else right).numpy()
                    )
                    natural.setdefault(arm, []).append(row["acc"])
        if pairs:
            for x, b in [
                ("fresh", "semantic"),
                ("fresh", "prob"),
                ("fresh", "replay"),
                ("formal", "constrained"),
            ]:
                r = boot(
                    [np.array(pairs[k], float) for k in [x, b]],
                    np.zeros(512) if t == "pets" else g,
                )
                stats.append(
                    dict(
                        task=t,
                        method=x,
                        control=b,
                        natural=np.mean(natural[x]) - np.mean(natural[b]),
                        **r,
                    )
                )
    threshold = 0.0
    for i, r in enumerate(sorted(stats, key=lambda z: z["p"])):
        threshold = max(threshold, min(1.0, r["p"] * (len(stats) - i)))
        r["holm"] = threshold
        r["pass"] = bool(
            r["delta"] >= 0.02
            and r["natural"] >= -0.01
            and r["lo"] > 0
            and threshold < 0.05
        )
    save("statistics", stats)
    save("runs", runs)
    save("learning_curves", rows)


def certify():
    with (O / "formal_certificates.jsonl").open("x") as stream:
        for t, a in PAIRS:
            d, _ = dataset(t, a)
            test = standard(raw(t, a, "test"), d.mu)
            seed = SEEDS[0]
            path = R / f"{t}-{a}/branches-{seed}.pt"
            branch = torch.load(path, weights_only=True)
            for arm in ["fresh", "formal", "semantic"]:
                for j in [0, 1, 3, 5] if arm == "fresh" else [5]:
                    h = branch["A-" + arm][0][j]
                    pred = (test.v @ h).argmax(-1)
                    other = torch.load(path, weights_only=True)["A-" + arm][0][j]
                    replay = (
                        torch.nn.functional.linear(test.v.flatten(0, 2), other.T)
                        .argmax(-1)
                        .reshape_as(pred)
                    )
                    assert torch.equal(pred, replay)
                    for i in range(len(pred)):
                        for e in [0, 1]:
                            p = pred[i, e].numpy()
                            for n in [4, 8] if t == "pets" else [4]:
                                event = p[:n] == p[0]
                                sr, nr = reasons(event, 0)
                                assert all(
                                    all(event[k] for k in range(n) if k & s == 0)
                                    for s in sr
                                )
                                assert all(not event[k] for k in nr)
                                item = {
                                    "task": t,
                                    "arch": a,
                                    "seed": seed,
                                    "arm": arm,
                                    "round": j,
                                    "source": int(test.ix[test.panel[i]]),
                                    "panel": i,
                                    "env": e,
                                    "pred": p[:n].tolist(),
                                    "label": int(test.labels[i]),
                                    "sufficient": sr,
                                    "necessary": nr,
                                    "status": "EXHAUSTIVE",
                                    "checkpoint": str(path),
                                }
                                stream.write(
                                    json.dumps(item, separators=(",", ":")) + "\n"
                                )


if __name__ == "__main__":
    analyze()
    certify()
