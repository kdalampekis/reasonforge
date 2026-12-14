import numpy as np

from mechanisms.design import ARMS, OUT, save


def read(name):
    return np.genfromtxt(
        OUT / (name + ".csv"), delimiter=",", names=True, encoding="utf8", dtype=None
    )


def main():
    a = read("scores")
    d = read("tasks")
    rng = np.random.default_rng(117)
    ix = rng.integers(0, 10, (10000, 5, 10))

    def vals(arm, col="strong"):
        z = np.sort(a[a["arm"] == arm], order=["seed", "budget"])
        return z[col].reshape(5, 10, 2)

    def pair(m, b):
        x = (vals(m) - vals(b)).mean(2)
        r = x[np.arange(5)[None, :, None], ix]
        return x, r

    outcomes = []

    def report(name, x, b):
        lo, hi = np.percentile(b, [1.25, 98.75])
        outcomes.append(
            {
                "contrast": name,
                "delta": x,
                "low": lo,
                "high": hi,
                "passScreen": x <= -0.02 and hi < 0,
            }
        )

    for m in ARMS[2:]:
        base = "aug" if m in ["sep", "inv", "combined"] else "combined"
        x, r = pair(m, base)
        report(m + "-" + base, x[2:].mean(), r[:, 2:].mean((1, 2)))
        if m == "complete":
            report(
                "interaction",
                x[2:].mean() - x[0].mean(),
                r[:, 2:].mean((1, 2)) - r[:, 0].mean(1),
            )
    save("gate", outcomes)
    table = []
    for m in ARMS:
        z = a[(a["count"] >= 3) & (a["arm"] == m)]
        row = {"arm": m}
        for k in [
            "mild",
            "medium",
            "strong",
            "natural",
            "macro",
            "worst",
            "covered",
            "shared",
            "flips",
            "falseRate",
        ]:
            row[k] = np.nanmean(z[k].astype(float))
        row["retention"] = z["retained"].sum() / z["eligible"].sum()
        table.append(row)
        print(m, np.round(vals(m).mean((1, 2)), 4))
    save("complex", table)
    for m in ["combined", "complete"]:
        print(m, "by count and budget", vals(m).mean(1))
        z = read("regions")
        z = z[(z["arm"] == m) & (z["term"] == 0) & (z["count"] >= 3)]
        for n in [32, 64]:
            for rare in [0, 1]:
                r = z[(z["budget"] == n) & (z["seed"] % 2 == rare)]
                print(n, rare, r["examples"].mean(), r["exclusive"].mean())
    print(
        "cost",
        a["seconds"].sum(),
        d["build"].sum(),
        "extra",
        d["extra"].mean(),
        d["difference"].mean(),
        (d["difference"] == 0).sum(),
    )
    print(
        "exposures",
        d["trainprior"].min(),
        (d["trainprior"] == 0.5).sum(),
        d["overlap"].max(),
        (a["sharedN"] > 0).sum(),
    )
    print(
        "wins",
        np.unique(np.sign(pair("complete", "combined")[0][2:]), return_counts=True),
    )


if __name__ == "__main__":
    main()
