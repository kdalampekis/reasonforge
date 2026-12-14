import csv
import json
from collections import defaultdict

import numpy as np
from matplotlib import pyplot as plt

from realworld.data import O, R
from realworld.evaluate import save
from realworld.replay import reconstruct


def main():
    groups = defaultdict(list)
    with (O / "learning_curves.csv").open() as f:
        for r in csv.DictReader(f):
            groups[r["task"], r["arch"], r["regime"], r["arm"], int(r["round"])].append(
                r
            )
    summary: list[dict] = []
    for (task, arch, regime, arm, j), items in groups.items():
        assert len(items) == 12
        summary.append(
            dict(
                task=task,
                arch=arch,
                regime=regime,
                arm=arm,
                round=j,
                **{
                    k: np.mean([float(x[k]) for x in items]) if items[0][k] else ""
                    for k in list(items[0])[6:]
                },
            )
        )
    save("means", summary)
    selected = ["fresh", "semantic", "replay", "prob", "formal", "constrained"]
    for name in ["curves", "frontier"]:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for ax, t, key, title in zip(
            axes,
            ["pets", "waterbirds"],
            ["shift", "worst"],
            ["Pet · shifted accuracy", "Waterbirds · worst group"],
            strict=True,
        ):
            data = [
                r
                for r in summary
                if r["task"] == t and r["arch"] == "resnet" and r["regime"] == "A"
            ]
            for arm in selected:
                z = [r for r in data if r["arm"] == arm]
                if name == "curves":
                    ax.plot(range(6), [100 * v[key] for v in z], ".-", label=arm)
                else:
                    ax.scatter(100 * z[-1]["acc"], 100 * z[-1][key], label=arm, s=60)
            if name == "frontier":
                top = -1
                line = []
                for r in sorted(
                    [
                        z
                        for z in data
                        if z["round"] == 5 and z["arm"] not in ["balanced", "dro"]
                    ],
                    key=lambda z: -z["acc"],
                ):
                    if r[key] > top:
                        top = r[key]
                        line.append([100 * r["acc"], 100 * top])
                    if r["arm"] not in selected:
                        ax.scatter(
                            100 * r["acc"], 100 * r[key], color="grey", alpha=0.5, s=18
                        )
                ax.plot(*zip(*line, strict=True), color="#333333", lw=1, ls="--")
            ax.set_title(title + " (%)")
            ax.set_xlabel("Round" if name == "curves" else "Natural accuracy (%)")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(alpha=0.2)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=6, loc="outside lower center", frameon=False)
        fig.savefig(O / (name + ".png"), dpi=170)
    records = {}
    with (O / "formal_certificates.jsonl").open() as f:
        for record in f:
            r = json.loads(record)
            if (
                r["task"] == "pets"
                and r["arch"] == "resnet"
                and r["arm"] == "fresh"
                and len(r["pred"]) == 4
            ):
                records[r["panel"], r["env"], r["round"]] = r
    with np.load(R / "pets-test/test.npz") as f:
        x = f["x"][f["panel"]]
        m = f["mask"]
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.6), layout="constrained")
    for row in range(2):
        for (i, e, j), r in records.items():
            if j != 0:
                continue
            z = records[i, e, 5]
            if (
                int(r["pred"][3] == r["label"]) != row
                or int(z["pred"][3] == r["label"]) == row
            ):
                continue
            images = reconstruct(x[i : i + 1], m[i : i + 1], e, "pets")[0]
            print("example", row, i, e, r, z)
            for k, ax in enumerate(axes[row]):
                ax.imshow(images[k])
                ax.set_xticks([])
                ax.set_yticks([])
                species = ["cat", "dog"]
                ax.set_title(
                    ["Original", "Left edit", "Right edit", "Both"][k]
                    + " · "
                    + species[r["label"]]
                )
                ax.set_xlabel(species[r["pred"][k]] + " → " + species[z["pred"][k]])
            axes[row, 0].set_ylabel(
                f"Panel {i}, env {e}\nSupport {r['sufficient']} → {z['sufficient']}"
            )
            break
        else:
            raise RuntimeError("no illustrated change")
    fig.savefig(O / "examples.png", dpi=155)


if __name__ == "__main__":
    main()
