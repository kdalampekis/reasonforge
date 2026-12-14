import numpy as np

from acquisition.core import ROOT as OLD
from acquisition.core import F, members, primes
from openworld.analysis import read
from openworld.world import targets


def main():
    for arm in ["entropy", "combined"]:
        total = unchanged = 0
        for path in OLD.iterdir():
            a = np.load(path / "split.npz")
            pool = a["pool"]
            y = F[a["target"]]
            d = np.load(path / (arm + ".npz"))
            initial = a["z"] > 0
            p = d["hist"][-1] > 0
            current = set(map(tuple, primes(p)))
            for r in a["original"]:
                u = members(r, pool)
                if tuple(r) in current and (y[u] != r[2]).any():
                    total += 1
                if tuple(r) in current and len(
                    set(d["u"]) & set(u[initial[u] != y[u]])
                ):
                    unchanged += 1
        print(arm, total, unchanged)
    det = read("detection")
    y = np.array([z for _, _, z, _, _ in targets()])[20:]

    def values(arm):
        return det.rejected[det.arm == arm][20:]

    rng = np.random.default_rng(1510)
    for control in ["entropy", "agnostic", "open"]:
        diff = values("hybrid") - values(control)
        avg = np.array([diff[(y == r).all(1)].mean() for r in np.unique(y, axis=0)])
        print(
            control,
            len(avg),
            avg.mean(),
            np.percentile(rng.choice(avg, (10000, len(avg))).mean(1), [2.5, 97.5]),
        )
    s = read("search")
    for name in ["hybrid", "entropy"]:
        t = s[(s.source == name) & (s.reject == 1)]
        print(
            name,
            len(t),
            sum(t.proposals > 0),
            sum(t.unique > 0),
            sum(t.tied == 1),
            t.seed[t.misses > 0],
        )
    e = read("evaluation")
    r = np.random.default_rng(1501)
    for name in ["direct", "distill", "hybrid"]:
        x = (e.error[e.method == name] - e.error[e.method == "full"])[20:]
        print(
            name,
            x.mean(),
            np.percentile(
                np.mean(
                    [r.choice(k, (10000, 20)).mean(1) for k in x.reshape(4, 20)], 0
                ),
                [2.5, 97.5],
            ),
        )


if __name__ == "__main__":
    main()
