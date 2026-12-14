from collections import Counter

import numpy as np

from conflicts.route import G


def read(name):
    return np.genfromtxt(
        "conflicts/" + name + ".csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf8",
    ).view(np.recarray)


def main():
    a = read("diagnosis")
    r = read("routing")
    s = read("students")
    e = read("exact")
    print("sizes", list(map(len, G)))
    for x in [e, e[e.arm == "hybrid"]]:
        print(
            "quadrants",
            np.bincount((x.mus > 0) * 2 + x.neuralWrong),
            "mus,mcs",
            x.mus.sum(),
            x.mcs.sum(),
            x.ties.sum(),
            x.seconds.sum(),
        )
    print("minimum", Counter(e.minimum.tolist()))
    rng = np.random.default_rng(161)
    for src in ["lr15", "clean", "noise"]:
        t = a[(a.source == src) & (a.mus > 0)]
        print(
            src,
            len(t),
            t.collision.sum(),
            t.violates.sum(),
            Counter(t.options.tolist()),
            Counter(t.possible.tolist()),
            t.time.sum(),
        )
        for m in ["ordinary", "size", "distance", "single", "all", "prob", "hybrid"]:
            b = r[(r.method == m) & (r.source == src)]
            c = b[b.prefix > 0]
            print(
                m,
                (c.miss == 0).sum(),
                round(c.prefix.mean(), 2),
                round(b.error.mean() * 100, 2),
                sum(c.choice == "sensor"),
                round(c["size"].mean(), 1),
            )
        if src == "lr15":
            continue
        out = []
        for m in ["all", "distance"]:
            b = s[(s.source == src) & (s.method == m)]
            out.append(b.error)
            print(
                m,
                "parent,student,lost,eligible",
                b.parent.mean(),
                b.error.mean(),
                b.lost.sum(),
                b.correct.sum(),
                b.error.reshape(4, 10).mean(1),
            )
        x = out[0] - out[1]
        print(
            "paired",
            x.mean(),
            np.percentile(
                np.mean(
                    [rng.choice(z, (10000, 10)).mean(1) for z in x.reshape(4, 10)], 0
                ),
                [2.5, 97.5],
            ),
            np.unique(x, return_counts=True),
        )
    print("time", s.seconds.sum())


if __name__ == "__main__":
    main()
