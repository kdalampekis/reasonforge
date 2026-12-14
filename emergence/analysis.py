import numpy as np
from scipy.stats import rankdata

from emergence.study import EPOCHS, OUT, I, design, save, summarize


def read(name):
    return np.genfromtxt(
        OUT / (name + ".csv"), names=True, delimiter=",", dtype=None, encoding="utf8"
    ).view(np.recarray)


def main():
    s = read("metrics")
    p = read("patches")

    def col(t, j=0, d="reachable", s=s):
        return s[(s.t == t) & (s.layer == j) & (s.domain == d)]

    rng = np.random.default_rng(72107)
    for t in EPOCHS:
        r = col(t)
        print(
            t,
            np.round(
                [
                    r.train.mean(),
                    r.risk.mean(),
                    r.warning.mean(),
                    (r.warning > 0).sum(),
                    r.multi.mean(),
                    r.extra.mean(),
                    *[
                        z
                        for j in (1, 2)
                        for z in (
                            col(t, j).sensitive.mean(),
                            col(t, j).collision.mean(),
                            (col(t, j).collision > 0).sum(),
                            col(t, j).mixed.mean(),
                        )
                    ],
                ],
                3,
            ),
        )
    print("law,truth,learned,extra,overlap,risk")
    for law in range(1, 5):
        _, y, _, _ = design(law, 0)
        a = summarize(y, I, I)[1]
        r = col(60)
        r = r[r.law == law]
        print(
            law,
            a["multi"],
            r.multi.mean(),
            r.extra.mean(),
            np.nanmean(r.overlap.astype(float)),
            r.risk.mean(),
        )
    for j in (1, 2):
        for name in ("observed", "reachable", "full"):
            r = col(60, j, name)
            print(
                j,
                name,
                r.states.mean(),
                r.terms.mean(),
                r.multi.mean(),
                r["size"].mean(),
            )
        r = col(60, j)
        print(
            "lossless but mistakes",
            ((r.collision == 0) & (r.error > 0)).sum(),
            "gap",
            np.mean(r.error - r.collision),
        )
        assert np.all(r.error >= r.collision)
    for start in [0, 12]:
        ix = rng.integers(12, size=(5000, 4, 12))

        def rank(v, ix=ix, start=start):
            return (
                rankdata(
                    v.reshape(4, 24)[np.arange(4)[None, :, None], ix + start], axis=2
                )
                - 6.5
            )

        y = rank(col(60).risk)

        def corr(a, y=y):
            return np.sum(a * y, (1, 2)) / np.maximum(
                1, np.sqrt(np.sum(a * a, (1, 2)) * np.sum(y * y, (1, 2)))
            )

        a = corr(rank(col(10).warning))
        b = corr(rank(col(10).train))
        print(start, "bootstrap", np.percentile([a, b, a - b], [2.5, 97.5], axis=1))
    res = []
    for j in [1, 2]:
        z = p[(p.layer == j) & (p.discord == 1)]
        print("discord", len(z) // 13)
        for m in [
            "first",
            "randomFirst",
            "union",
            "random",
            "largest",
            "whole",
            "ablate",
        ]:
            r = z[z.mode == m]
            print(
                j,
                m,
                np.round(
                    [
                        r.flip.mean(),
                        (r.witness >= 0).mean(),
                        r.same.mean(),
                        (r.flip * (r.witness >= 0)).mean(),
                    ],
                    4,
                ),
            )
        a = z[z.mode == "union"]
        b = z[z.mode == "random"]
        assert (a.seed == b.seed).all() and (a.a == b.a).all()
        for outcome in ["flip", "reachableFlip"]:
            delta = (
                a.flip - b.flip
                if outcome == "flip"
                else a.flip * (a.witness >= 0) - b.flip * (b.witness >= 0)
            )
            draws = np.zeros(5000)
            for law in range(1, 5):
                vals = [
                    delta[a.seed == seed].mean()
                    for seed in np.unique(a.seed[a.law == law])
                ]
                draws += rng.choice(vals, (5000, len(vals))).mean(1) / 4
                res.append(
                    {
                        "layer": j,
                        "outcome": outcome,
                        "law": law,
                        "parents": len(vals),
                        "delta": np.mean(vals),
                    }
                )
            print(
                outcome,
                sum(r["delta"] for r in res[-4:]) / 4,
                np.percentile(draws, [2.5, 97.5]),
            )
    save("contrasts", res)


if __name__ == "__main__":
    main()
