"""Generate P3 tables from immutable evaluation records."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reasonforge.core import digest

A = Path("artifacts")
R = Path("results/p3")


def read(path: Path):
    return json.loads(path.read_text())


def write(name: str, rows: list[dict]) -> None:
    with (R / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def interval(diff: list) -> str:
    x = np.array(diff) * 100
    lo, hi = np.percentile(
        np.random.default_rng(477).choice(x, (10000, len(x))).mean(1), [2.5, 97.5]
    )
    return f"{x.mean():+.2f} ± {x.std(ddof=1):.2f} [{lo:+.2f}, {hi:+.2f}]"


def mean(rows: list, key: str) -> float:
    return float(np.mean([r[key] for r in rows]))


def main() -> None:
    rows = []
    images = []
    costs = []
    changes = {
        r["key"]: r
        for r in map(json.loads, (R / "changes.jsonl").read_text().splitlines())
    }
    lines = [
        "# P3 measured tables",
        "",
        "Each comparison uses five seeds. Accuracies are percentages. Δ shows mean paired change in percentage points ± sample SD [95% paired seed bootstrap interval, 10,000 resamples]. L1 pools corrected original edits. L2, L3 and L4 count seeds. L3 covers the full nuisance set. C and I sum assignment counts over five functions. Time is summed seconds per arm, excluding common preparation and downstream audits.",
        "",
    ]
    for file in sorted((A / "strategies_v1").glob("*_*/done.json")):
        p = file.parent
        trials = read(file)["rows"]
        base = trials[0]
        inp = read(p / "inputs.json")
        for r in trials:
            arm = r["arm"]
            score = r["metrics"]
            change = changes.get(p.name + "_" + arm, {})
            groups = r["L3"]
            gains = [
                len(set(v["sensitive"]) - set(u["sensitive"]))
                for u, v in zip(base["L3"], groups)
            ]
            losses = [
                len(set(u["sensitive"]) - set(v["sensitive"]))
                for u, v in zip(base["L3"], groups)
            ]
            rows.append(
                {
                    "task": r["task"],
                    "seed": r["seed"],
                    "arm": arm,
                    "hash": r["model"] or r["table"],
                    "parent": r["parent"],
                    "seconds": r["seconds"],
                    "steps": r["updates"],
                    "iid": score["iid"],
                    "independent": score["independent"],
                    "reverse": score["reverse"],
                    "worst": score["worst"],
                    "drift": score["drift"],
                    "delta": score["independent"] - base["metrics"]["independent"],
                    "corrected": r["L1"][0],
                    "original": r["L1"][1],
                    "eliminated": int(r["L2"]["status"] == "REFUTED"),
                    "invariant": int(groups[-1]["status"] == "PROVED"),
                    "improved": int(r["L4"]),
                    "pairsA": groups[0]["pairs"],
                    "pairsB": groups[1]["pairs"],
                    "pairsAll": groups[2]["pairs"],
                    "newSensitive": gains,
                    "lostSensitive": losses,
                    "oldReason": inp["reasons"][0]["fixed"],
                    "newReason": r["new_reason"],
                    "oldClass": inp["reasons"][0]["label"],
                    "newClass": r["new_label"],
                    "eight": r["multi"],
                    "complete": r["complete"],
                    "C": change.get("corrupted", 0),
                    "I": change.get("improved", 0),
                    "newFailures": len(score["new_failures"]),
                    "sources": r["sources"],
                    "updatesPool": r["n"],
                }
            )
            if arm == "cegis":
                costs.append({"seed": r["seed"], "trace": r["trace"]})
    assert len(rows) == 310
    write("strategies.csv", rows)
    (R / "cegis.json").write_text(json.dumps(costs, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for task, ax in zip(("D0", "F2"), axes):
        group = [r for r in rows if r["task"] == task]
        lines.extend(
            [
                f"## {task}",
                "",
                "|Arm|IID|Independent|Δ independent|Reverse|Worst|L1|L2|L3|L4|C|I|s|",
                "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in dict.fromkeys(r["arm"] for r in group):
            g = [r for r in group if r["arm"] == arm]
            assert len(g) == 5

            def total(k, g=g):
                return sum(r[k] for r in g)

            lines.append(
                f"|{arm}|{100 * mean(g, 'iid'):.2f}|{100 * mean(g, 'independent'):.2f}|{interval([r['delta'] for r in g])}|{100 * mean(g, 'reverse'):.2f}|{100 * mean(g, 'worst'):.2f}|{total('corrected')}/{total('original')}|{total('eliminated')}|{total('invariant')}|{total('improved')}|{total('C') if task == 'D0' else '—'}|{total('I') if task == 'D0' else '—'}|{total('seconds'):.2f}|"
            )
        lines.append("")
        names = [
            "single",
            "multi",
            "iterative",
            "pair",
            "preserve",
            "hybrid",
            "uniform",
            "project",
            "zero",
        ]
        for i, arm in enumerate(names):
            x = [r["delta"] * 100 for r in group if r["arm"] == arm]
            ax.scatter(x, i + np.linspace(-0.13, 0.13, 5), color="#20747a", s=16)
            ax.plot([np.mean(x)] * 2, [i - 0.25, i + 0.25], color="#cc512b", lw=3)
        ax.axvline(0, color="#777", lw=1, ls=":")
        ax.set(
            yticks=range(len(names)),
            yticklabels=names,
            title=task,
            xlabel="Change in independent accuracy (pp)",
        )
        ax.invert_yaxis()
    fig.suptitle("Paired changes by seed   •   Orange marks the mean")
    fig.savefig(R / "effects.png", dpi=150)
    for file in sorted((A / "images_v1").glob("*/done.json")):
        d = read(file)
        b = d["rows"][0]
        for row in d["rows"]:
            v = read(
                A / "image_audit_v1" / (file.parent.name + "_" + row["mode"] + ".json")
            )
            images.append(
                {
                    "task": d["dataset"],
                    "architecture": d["architecture"],
                    "seed": d["seed"],
                    "mode": row["mode"] if not d["clean"] else "control",
                    "hash": row["sha"],
                    "seconds": row["seconds"],
                    "iid": row["iid"],
                    "independent": row["independent"],
                    "reverse": row["reverse"],
                    "delta": row["reverse"] - b["reverse"],
                    "vary": row["vary"],
                    "robust": row["robust"],
                    "failures": row["failures"],
                    "sizes": v.get("sizes"),
                    "disagreements": v.get("disagreements"),
                }
            )
    assert len(images) == 140
    write("images.csv", images)
    lines.extend(
        [
            "## D2",
            "",
            "Vary and robust are average source counts out of 500 development images. Control is a separately trained independent-code parent.",
            "",
            "|Data|Model|Mode|IID|Independent|Reverse|Δ reverse|Vary|Robust|Train s|",
            "|---|---|---|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for key in dict.fromkeys((r["task"], r["architecture"], r["mode"]) for r in images):
        g = [r for r in images if (r["task"], r["architecture"], r["mode"]) == key]
        lines.append(
            "|"
            + "|".join(key)
            + f"|{100 * mean(g, 'iid'):.2f}|{100 * mean(g, 'independent'):.2f}|{100 * mean(g, 'reverse'):.2f}|{interval([r['delta'] for r in g]) if key[-1] != 'control' else '—'}|{mean(g, 'vary'):.1f}|{mean(g, 'robust'):.1f}|{sum(r['seconds'] for r in g):.2f}|"
        )
    budget = []
    for f in sorted((A / "budget_v1").glob("*.json")):
        b = read(f)
        assert digest(f.with_suffix(".pt").read_bytes()) == b["model"]
        budget.append(
            {
                k: b[k]
                for k in (
                    "seed",
                    "cap",
                    "spread",
                    "n_source",
                    "positive",
                    "corrected",
                    "model",
                    "seconds",
                )
            }
            | {
                "independent": b["metrics"]["independent"],
                "reverse": b["metrics"]["reverse"],
                "pairs": b["dependence"]["pairs"],
            }
        )
    assert len(budget) == 50
    write("budget.csv", budget)
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    lines.extend(
        [
            "",
            "## F2 budget",
            "",
            "|Cap|Concentrated sources|Spread sources|Concentrated acc|Spread acc|Δ spread|",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for cap in (1, 5, 20, 100, 500):
        a, b = [
            [r for r in budget if r["spread"] == v and r["cap"] == cap] for v in (0, 1)
        ]
        assert [i["seed"] for i in a] == [i["seed"] for i in b]
        lines.append(
            f"|{cap}|{mean(a, 'n_source'):.1f}|{mean(b, 'n_source'):.1f}|{mean(a, 'independent') * 100:.2f}|{mean(b, 'independent') * 100:.2f}|{interval([y['independent'] - x['independent'] for x, y in zip(a, b)])}|"
        )
    for spread, color in enumerate(("#b85029", "#167276")):
        caps = [1, 5, 20, 100, 500]
        ax.plot(
            list(map(str, caps)),
            [
                100
                * mean(
                    [r for r in budget if r["cap"] == cap and r["spread"] == spread],
                    "independent",
                )
                for cap in caps
            ],
            "o-",
            color=color,
            label=["Concentrated", "Spread"][spread],
        )
    ax.set(
        xlabel="Distinct failure rows",
        ylabel="Independent accuracy (%)",
        title="Redundant cues, 60 updates each",
    )
    ax.legend()
    fig.savefig(R / "budget.png", dpi=150)
    (R / "tables.md").write_text("\n".join(lines) + "\n")
    print(
        "Strategy wall seconds",
        sum(r["seconds"] for r in rows),
        "D2 training",
        sum(r["seconds"] for r in images),
        "budget",
        sum(r["seconds"] for r in budget),
    )
    print(
        "D2 sizes",
        np.sum([r["sizes"] for r in images if r["sizes"]], axis=0),
        "disagreements",
        sum(r["disagreements"] or 0 for r in images),
    )
    print("D2 base/failure")
    for arm in ("base", "failure"):
        print(
            arm,
            np.sum(
                [r["sizes"] for r in images if r["mode"] == arm and r["sizes"]], axis=0
            ),
        )


if __name__ == "__main__":
    main()
