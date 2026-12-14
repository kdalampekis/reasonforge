"""Post hoc coverage of original teacher errors and student uncertainty."""

import csv
import hashlib
import json

import numpy as np

from iterative.audit import OUT, save
from iterative.extension import bits, inputs, net, replay, restore, root
from iterative.signals import GROUP


def read(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def summarize(panel):
    data = read(panel + "_cells") + read(panel + "_student")

    def value(k):
        return np.array([float(v["shift"]) for v in data if v["arm"] == k]).reshape(
            8, 2
        )

    draw = np.random.default_rng(8310).integers(8, size=(20000, 8))
    contrasts = []
    for k, ref in [
        ("property", "shuffle"),
        ("property", "support"),
        ("property", "uniform"),
        ("uniform", "support"),
        ("hybrid", "hybridShuffle"),
        ("kd", "support"),
        ("oracle", "uniform"),
    ]:
        d = (value(k) - value(ref)).mean(1)
        lo, hi = np.percentile(d[draw].mean(1), [2.5, 97.5])
        contrasts.append(
            [panel, k, ref, d.mean(), lo, hi, d[::2].mean(), d[1::2].mean()]
        )
    rows = []
    for d in sorted(root(panel + "_student").iterdir()):
        seed, a = map(int, d.name.split("-"))
        src = root(panel) / d.name
        q, x, y = inputs(seed)
        m = net(16 + (panel == "new"), a)
        restore(m, src, "parent")
        p = replay(m, bits(q, m[0].in_features))[0] > 0
        h = np.load(d / "history.npz")
        assert len(h["support_ids"]) == len(h["uniform_ids"])
        log = json.loads((src / "logs.json").read_text())
        for k in ["uniform", "support"]:
            j = h[k + "_ids"]
            assert len(set(j)) == len(j)
            if k == "support":
                assert not (p[j] != y[j]).any()
            rows.append(
                {
                    "panel": panel,
                    "seed": seed,
                    "arch": a,
                    "arm": k,
                    "count": len(j),
                    "wrong": (p[j] != y[j]).sum(),
                    "new": len(set(j) - set(x)),
                    "sources": len(set(j // 256 * 16 + j % 16)),
                    "positive": y[j].sum(),
                    "available": (p != y).sum(),
                    "rejected": log["fresh"]["errors"] - log["hard"]["errors"],
                    "twoDifferent": int(
                        log["two"]["batches"] != log["fresh"]["batches"]
                    ),
                    "completeDifferent": int(
                        log["complete"]["batches"] != log["fresh"]["batches"]
                    ),
                }
            )
    return rows, [
        dict(
            zip(
                ["panel", "arm", "ref", "mean", "low", "high", "odd", "even"],
                v,
                strict=True,
            )
        )
        for v in contrasts
    ]


def gate(panel):
    pairs = {(v["arm"], v["ref"]): v for v in read(panel + "_pairs")}
    clean = {v["arm"]: float(v["clean"]) for v in read(panel + "_means")}
    return {
        k
        for k in GROUP
        if clean[k] >= clean["parent"] - 2
        and all(
            float(pairs[k, ref]["mean"]) >= 2
            and (panel == "dev" or float(pairs[k, ref]["low"]) > 0)
            for ref in ["fresh", k + "_control"]
        )
    }


def manifest():
    for name in ["dev", "new", "dev_student", "new_student", "interrupted"]:
        for p in sorted(root(name).rglob("*")):
            if p.is_file():
                yield hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p) + "\n"


if __name__ == "__main__":
    a, b = summarize("dev")
    c, d = summarize("new")
    save("support", a + c)
    save("student_pairs", b + d)
    print("eligible", gate("dev") & gate("new"))
    with (OUT / "extension.sha256").open("x") as h:
        h.writelines(manifest())
