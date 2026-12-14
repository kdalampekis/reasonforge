import matplotlib.pyplot as plt
import numpy as np

from acquisition.core import ARMS, OUT, F


def read(name):
    return np.genfromtxt(
        OUT / (name + ".csv"), delimiter=",", names=True, dtype=None, encoding="utf8"
    ).view(np.recarray)


def main():
    p = read("performance")
    s = read("status")
    q = read("queries")
    m = read("motion")
    print(len(F), "hypotheses")
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    final = {}
    for name in ARMS:
        a = p[p.mode == name]
        z = a.error.reshape(-1, 9)
        final[name] = z[:, -1]
        b = s[(s.mode == name) & (s.step == 8)]
        t = q[q.mode == name]
        print(
            name,
            np.round(
                [
                    *z.mean(0)[[0, 4, 8]],
                    a.bits[a.step == 8].mean(),
                    t.mistake.sum(),
                    t.selectSeconds.sum(),
                    t.trainSeconds.sum(),
                    m.regret[m.mode == name].mean(),
                    b.unknown.sum(),
                    b.partial.sum(),
                    b.legitimate.sum(),
                    b.defective.sum(),
                ],
                4,
            ),
        )
        ax.plot(
            range(9),
            z.mean(0) * 100,
            label=name,
            marker=".",
            lw=2.5 if name in ["combined", "entropy"] else 1,
        )
    ax.set_xlabel("Additional labels")
    ax.set_ylabel("Mean held-out error (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(OUT / "learning.png", dpi=175)
    delta = final["combined"] - final["entropy"]
    print(
        "primary",
        delta.mean(),
        np.percentile(
            np.random.default_rng(1214).choice(delta, (10000, 40)).mean(1), [2.5, 97.5]
        ),
        np.unique(np.sign(delta), return_counts=True),
    )
    a = read("proofs")
    b = read("cohort")
    assert np.allclose(a.prob, b.prior)
    print(
        "proof",
        len(a),
        a.valid.sum(),
        a.globalValid.sum(),
        a.seconds.sum(),
        np.unique(b.initial, return_counts=True),
        ((a.prob - a.valid) ** 2).mean(),
    )
    print("misspec", read("limits").misled.sum())
    a = read("answers")
    print("answers", np.unique(a.answer[a.method == "rules"], return_counts=True))
    for src in ["points", "rules"]:
        t = read("batch")
        t = t[t.method == src]
        print(
            src,
            t.calls.sum(),
            t.seconds.sum(),
            t.certified.sum(),
            np.log2(t.versions).mean(),
        )
        z = read("transfer")
        v = read("synthesis")
        for name in np.unique(z.arm):
            h = z[(z.source == src) & (z.arm == name)]
            y = v[(v.source == src) & (v.arm == name)]
            print(name, h.error.mean(), y.fitError.mean(), y.fidelity.mean())
    t = read("relations")
    for kind in ["pair", "feature"]:
        r = t[t.kind == kind]
        print(kind, len(r), r.same.sum(), r.reads.sum())


if __name__ == "__main__":
    main()
