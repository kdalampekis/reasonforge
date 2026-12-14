from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

from controller.base import OUT, save


def read(name):
    return np.genfromtxt(
        OUT / (name + ".csv"), names=True, delimiter=",", encoding="utf8", dtype=None
    ).view(np.recarray)


def main():
    a = read("matched")
    b = read("cycles")
    c = read("decisions")
    rng = np.random.default_rng(1717)
    results = []

    def interval(name, x):
        vectors = x.reshape(4, -1)
        means = np.mean([rng.choice(z, (10000, len(z))).mean(1) for z in vectors], 0)
        lo, hi = np.percentile(means, [2.5, 97.5])
        results.append(
            {
                "name": name,
                "delta": x.mean(),
                "low": lo,
                "high": hi,
                "wins": sum(x < 0),
                "ties": sum(x == 0),
                "loss": sum(x > 0),
            }
        )

    for src in ["clean", "noise"]:
        for rule in ["sharedSensor", "noSensor"]:
            z = a[(a.source == src) & (a.condition == rule)]
            for m in ["distance", "prob", "shuffle"]:
                interval(
                    src + rule + m, z.error[z.mode == "all"] - z.error[z.mode == m]
                )
            for m in ["all", "distance", "prob", "shuffle"]:
                t = z[z.mode == m]
                print(
                    src,
                    rule,
                    m,
                    t.error.mean(),
                    t.fidelity.mean(),
                    t.same.sum(),
                    t.lost.sum(),
                    t.fixed.sum(),
                )
    print("E1 seconds", a.seconds.sum())
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    for m in ["distance", "all", "prob", "verified"]:
        v = b[b.mode == m]
        print(
            m,
            "query errors",
            v.wrong.sum(),
            "neural MUS train query",
            *[v[k].sum() for k in ["neural", "symbolic", "train", "query"]],
        )
        errors = [v.prior[v.t == 1].mean()]
        for t in [1, 2, 3]:
            z = v[v.t == t]
            errors.append(z.error.mean())
            print(
                t,
                z.error.mean(),
                z.lost.sum(),
                z.fixed.sum(),
                z.initialLoss.sum(),
                z.bad.sum(),
                z.after.sum(),
                (z.mus > 0).sum(),
            )
        ax.plot(range(4), np.array(errors) * 100, marker="o", label=m)
    ax.set_xticks(range(4), ["Parent", "Cycle 1", "Cycle 2", "Cycle 3"])
    ax.set_ylabel("Held-out error (%)")
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "trajectory.png", dpi=170)
    for t in [1, 2, 3]:
        z = b[b.t == t]
        for mode in ["distance", "prob", "verified"]:
            interval(
                "cycle" + str(t) + mode,
                z.error[z.mode == "all"] - z.error[z.mode == mode],
            )
    print("queries matched", sum(b.i[b.mode == "all"] == b.i[b.mode == "distance"]))
    for src in ["clean", "noise"]:
        z = c[c.source == src]
        for m in ["prob", "formal"]:
            h = z[z.mode == m]
            print(
                src,
                m,
                Counter(h.action),
                h.reviewHit.sum(),
                h.read.sum(),
                h.prior.mean(),
                h.error.mean(),
                h.student.mean(),
                h.time.sum(),
                h.formalSeconds.sum(),
                (h.mus > 0).sum(),
            )
        f = z[z.mode == "formal"]
        p = z[z.mode == "prob"]
        print("different", sum((f.x != p.x) | (f.action != p.action)))
        interval(src + "formal", f.error - p.error)
    for key in ["error", "student"]:
        interval(
            "paired" + key,
            (c[key][c.mode == "formal"] - c[key][c.mode == "prob"])
            .reshape(-1, 2)
            .mean(1),
        )
    save("intervals", results)


if __name__ == "__main__":
    main()
