import numpy as np

from reuse.core import OUT, save


def read(name):
    return np.genfromtxt(
        OUT / (name + ".csv"), delimiter=",", names=True, dtype=None, encoding="utf8"
    ).view(np.recarray)


def vec(a, m, col):
    b = a[a.mode == m]
    return np.array([b[col][b.seed == i].mean() for i in np.unique(b.seed)])


def main():
    a, b, c, d, e = [
        read(n) for n in ["study8", "study9", "probe8", "sequential8", "organization8"]
    ]
    q = c[(c.t == 20) & (c.n == 12)]
    rng = np.random.default_rng(8371)
    out = []
    for r, m, n, control in [
        (a, "complete", "sep", "shuffled"),
        (a, "guided", "fresh", "random"),
        (b, "early_complete", "late_complete", "early_aug"),
        (q, "complete", "sep", "shuffled"),
    ]:
        col = "error" if r is q else "shift"
        diff = vec(r, m, col) - vec(r, n, col)
        extra = vec(r, m, col) - vec(r, control, col)
        if r is b:
            extra = diff - (vec(r, control, col) - vec(r, "late_aug", col))
        boot = np.mean(
            [rng.choice(z, (10000, 8)).mean(1) for z in diff.reshape(4, 8)], axis=0
        )
        lo, hi = np.percentile(boot, [0.625, 99.375])
        out.append(
            {
                "outcome": col,
                "arm": m,
                "control": n,
                "delta": diff.mean(),
                "lo": lo,
                "hi": hi,
                "specific": extra.mean(),
                "eligible": hi < 0 and diff.mean() <= -0.02,
            }
        )
    save("primary", out)
    for r in [a, b]:
        print("params,uniform,shift,test,shift1,shift2,flips,train,seconds")
        for m in np.unique(r.mode):
            print(
                m,
                np.round(
                    [
                        vec(r, m, k).mean()
                        for k in [
                            "params",
                            "uniform",
                            "shift",
                            "test",
                            "shift1",
                            "shift2",
                            "flips",
                            "train",
                            "seconds",
                        ]
                    ],
                    4,
                ),
            )
    print(
        "count valid survive stable raw gray changed probe errors by n at 20, by t at 12, reaches80 at n12, old change, task1 change, final task"
    )
    for m in np.unique(e.mode):
        x = e[e.mode == m]
        t = c[c.mode == m]
        z = d[(d.mode == m) & (d.task == 1)]
        u = d[(d.mode == m) & (d.task == 0)]
        print(
            m,
            np.round(
                [
                    *[
                        x[k].mean()
                        for k in ["count", "valid", "survive", "stable", "raw", "gray"]
                    ],
                    (x.raw != x.gray).sum(),
                    *[t.error[(t.n == n) & (t.t == 20)].mean() for n in [4, 12, 24]],
                    *[t.error[(t.n == 12) & (t.t == j)].mean() for j in [0, 5, 20, 40]],
                    (t.error[t.n == 12].reshape(-1, 4).min(1) <= 0.2).sum(),
                    (z.old - z.original).mean(),
                    (z.one - u.one).mean(),
                    z.current.mean(),
                ],
                4,
            ),
        )
    print("cost", a.seconds.sum(), b.seconds.sum())


if __name__ == "__main__":
    main()
