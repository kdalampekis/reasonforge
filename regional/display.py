"""Build summaries and plot only from saved measurements."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from regional.summarize import LIMITED, LOOP, OUT, read, write


def build():
    m = read("means")
    risk = read("risk")
    matched = read("matched")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    colors = ["#a53736", "#243c70", "#05765e", "#8050aa", "#bb7c04", "#6c7b89"]
    summary = []
    calibration = []
    pairs = []
    for i, task in enumerate(["switch", "andor"]):

        def vals(a, k, task=task):
            return np.array(
                [float(v[k]) for v in m if v["task"] == task and v["arm"] == a]
            )

        y0 = vals("parent", "shift")[0]
        for a in LOOP:
            y = np.r_[y0, vals(a, "shift")]
            hit = np.flatnonzero(y >= 80)
            n = vals(a, "atRisk").sum()
            count = vals(a, "again").sum()
            summary.append(
                {
                    "task": task,
                    "arm": a,
                    "final": y[-1],
                    "gain": y[-1] - y0,
                    "events": count,
                    "atRisk": n,
                    "conditional": count / n if n else "undefined",
                    "unique": vals(a, "unique")[-1],
                    "plateau": int((abs(np.diff(y)[-3:]) < 0.25).all()),
                    "steps80": 12 * int(hit[0]) if len(hit) else "unreached",
                    "zeroSteps": sum(
                        float(v["fraction"]) == 0
                        for v in read("cells")
                        if v["arm"] == a and (int(v["seed"]) < 9106) == (i == 0)
                    ),
                    "cpu": vals(a, "cpu").sum(),
                }
            )
        for a in ["flat", "boundary"]:
            rows = [
                v
                for v in matched
                if (int(v["seed"]) < 9106) == (i == 0)
                and v["arm"] == a
                and int(v["r"]) == (10 if a == "flat" else 1)
            ]
            delta = np.array([float(r["formal"]) - float(r["matched"]) for r in rows])
            lo, hi = np.percentile(
                delta[np.random.default_rng(9450).integers(5, size=(20000, 5))].mean(1),
                [2.5, 97.5],
            )
            pairs.append(
                {"task": task, "arm": a, "mean": delta.mean(), "low": lo, "high": hi}
            )
        for env in ["clean", "uniform", "reverse"]:
            diff = [
                abs(float(r["estimated"]) - float(r[env]))
                for r in risk
                if (int(r["seed"]) < 9106) == (i == 0)
            ]
            calibration.append(
                {
                    "task": task,
                    "environment": env,
                    "meanAbsoluteRiskError": np.mean(diff),
                }
            )
        for j, arms in enumerate(
            [
                ["fresh", "static", "flat", "region", "combined", "hard"],
                ["contrast", "diverse", "uniform", "complete", "sufficient", "margin"],
            ]
        ):
            ax = axes[i, j]
            for a, c in zip(arms, colors, strict=True):
                v = vals(a, "shift")
                if j == 0:
                    ax.plot(range(11), np.r_[y0, v], "-o", label=a, color=c, ms=3)
                else:
                    assert a in LIMITED
                    ax.plot([5, 10, 25, 50, 100], v, "-o", label=a, color=c, ms=3)
            ax.set_title(
                ("Switch" if not i else "AND–OR")
                + ("   /   repair" if not j else "   /   label acquisition"),
                loc="left",
                weight="bold",
            )
            ax.set_ylabel("Shift accuracy (%)")
            ax.set_xlabel("Additional labels" if j else "Rounds")
            ax.set_xticks([5, 10, 25, 50, 100] if j else range(11))
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.legend(
                    ncol=3,
                    fontsize=9,
                    frameon=False,
                    loc="lower center",
                    bbox_to_anchor=(0.5, 1.09),
                )
    fig.savefig(OUT / "trajectory.png", dpi=160)
    write("stability", summary)
    write("calibration", calibration)
    write("matched_pairs", pairs)


if __name__ == "__main__":
    build()
