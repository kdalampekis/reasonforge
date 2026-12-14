import matplotlib.pyplot as plt
import numpy as np

from openworld.prior import save
from openworld.world import ARMS, ROOT, G, H, L, targets


def read(name):
    return np.genfromtxt(
        "openworld/" + name + ".csv",
        names=True,
        delimiter=",",
        encoding="utf8",
        dtype=None,
    ).view(np.recarray)


def main():
    det = read("detection")
    h = read("history")
    search = read("search")
    order = read("ordering")
    integration = read("integration")
    print("grammar", len(H), len(G), len(L))
    ylist = np.array([y for _, _, y, _, _ in targets()])
    print("unique", [len(np.unique(z, axis=0)) for z in ylist.reshape(5, 20, 64)])
    print("initial", np.sum(det.first[det.arm == "random"].reshape(5, 20) == 0, 1))

    def rejected(m):
        return det.rejected[det.arm == m][20:]

    delta = rejected("hybrid") - rejected("entropy")
    rng = np.random.default_rng(150)
    for val in [delta]:
        print(
            "difference",
            val.mean(),
            np.percentile(
                np.mean(
                    [rng.choice(x, (10000, 20)).mean(1) for x in val.reshape(4, 20)], 0
                ),
                [2.5, 97.5],
            ),
            np.unique(val, return_counts=True),
        )
    print(
        "table-weighted",
        np.mean(
            [
                delta[(ylist[20:] == y).all(1)].mean()
                for y in np.unique(ylist[20:], axis=0)
            ]
        ),
    )
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for arm in ARMS:
        a = det[det.arm == arm]
        b = h[(h.arm == arm) & (h.kind != "inside")]
        print(
            arm,
            a.rejected.reshape(5, 20).sum(1),
            a.rejected[20:].sum(),
            a.first[20:].mean(),
            round(b.seconds.sum(), 4),
            b.unanimous.sum(),
            ((b.unanimous == 1) & (b.closed != b.label)).sum(),
        )
        if arm in ["random", "entropy", "formal", "consensus", "hybrid", "open"]:
            ax.plot(
                range(11),
                [(a.first[20:] <= j).mean() * 100 for j in range(11)],
                label=arm,
                marker=".",
            )
    ax.set_ylabel("Out-of-family parents rejected (%)")
    ax.set_xlabel("Additional labels")
    ax.legend(ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("openworld/rejection.png", dpi=180)
    for prob in [h.closed, h.open]:
        likelihood = np.where(h.label == 1, prob, 1 - prob)
        print(
            "loss",
            np.mean(-np.log2(likelihood.clip(1e-9, 1))),
            np.mean((prob - h.label) ** 2),
            sum(likelihood == 0),
        )
    print("posterior unknown", det.unknown.reshape(5, 20, 9).mean((1, 2)))
    scores = []
    for source in ["entropy", "hybrid"]:
        a = search[search.source == source]
        print(
            source,
            "rejected",
            a.reject.sum(),
            "reveal",
            a.reveal.sum(),
            "new",
            a.unique.sum(),
            "improve",
            (a.misses < a.baseMiss).sum(),
            "inconsistent",
            (a.misses > 0).sum(),
            "cost",
            a.seconds.sum(),
        )
        for j, mode in enumerate(["simple", "near", "reason", "full"]):
            errs = []
            for seed in a.seed[a.reject == 1]:
                path = ROOT / str(seed)
                f = np.load(path / "task.npz")
                g = np.load(path / (source + "search.npz"))
                p = g["spec"] if j == 3 else g["selected"][j]
                errs.append((p[f["test"]] != f["y"][f["test"]]).mean())
            r = order[
                (order.source == source)
                & (order.mode == mode)
                & np.isin(order.seed, a.seed[a.reject == 1])
            ]
            print(mode, r.found.sum(), r.checks.sum(), np.mean(errs))
    for seed, kind, y, _, test in targets():
        path = ROOT / str(seed)
        with np.load(path / "outputs.npz") as models:
            for name in models.files:
                scores.append(
                    {
                        "seed": seed,
                        "kind": kind,
                        "method": name,
                        "error": (models[name][test] != y[test]).mean(),
                    }
                )
    save("evaluation", scores)
    v = read("evaluation")
    for m in np.unique(v.method):
        z = v.error[v.method == m].reshape(5, 20)
        print(
            m,
            np.round(z.mean(1), 4),
            z[1:].mean(),
            integration.miss[integration.method == m].sum(),
        )
    print("time", integration.seconds.sum())


if __name__ == "__main__":
    main()
