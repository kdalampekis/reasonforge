import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reasonforge.core import digest
from reasonforge.lab.operators import REGISTRY, Budget, Proposal, Request, history

R = Path("results/next")
A = Path("artifacts")


def read(p: Path):
    return json.loads(p.read_text())


def write(name: str, rows: list) -> None:
    with (R / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def ci(x: list) -> str:
    y = 100 * np.asarray(x)
    l, h = np.percentile(
        np.random.default_rng(77).choice(y, (10000, len(y))).mean(1), [2.5, 97.5]
    )
    return f"{y.mean():+.2f} ± {y.std(ddof=1):.2f} [{l:+.2f}, {h:+.2f}]"


def pareto(values: np.ndarray) -> np.ndarray:
    return np.array(
        [not np.any((values <= v).all(1) & (values < v).any(1)) for v in values]
    )


def mean(g: list, key: str) -> float:
    return float(np.mean([r[key] for r in g]))


def main() -> None:
    data = []
    diagnoses = []
    lines = [
        "# Geometry results",
        "",
        "Paired seeds 11, 23, 37, 53, 71. Changes in percentage points ± sample SD [paired seed percentile interval, 10,000 draws]. C, I and preserved rules are totals across seeds. L2 counts target refutations. Norm and fit seconds are means. A star indicates nondominance with cost included.",
        "",
        "|Arm|Δ independent|IID %|C|I|Rules / 64|L2 / 5|L4 / 5|Norm|s|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for file in sorted((A / "geometry_v2").glob("*/done.json")):
        info = read(file.parent / "analysis.json")
        diagnoses.append(info)
        for r in read(file)["rows"]:
            m = r["metrics"]
            l4 = (
                m["iid"] >= info["base"]["iid"] - 0.02
                and r["delta"] > 0
                and not m["new_failures"]
            )
            data.append(
                {
                    k: r[k]
                    for k in [
                        "seed",
                        "arm",
                        "seconds",
                        "distance",
                        "model",
                        "table",
                        "delta",
                        "improved",
                        "corrupted",
                        "losses",
                        "kept",
                        "rules",
                        "fraction",
                        "corrected_pool",
                        "guard",
                        "new",
                    ]
                }
                | {
                    "l2": int(r["proof"]["status"] == "REFUTED"),
                    "l3": r["dependence"]["status"],
                    "l4": int(l4),
                    "pairs": r["dependence"]["pairs"],
                    "iid": m["iid"],
                    "independent": m["independent"],
                    "reverse": m["reverse"],
                    "worst": m["worst"],
                }
            )
    assert len(data) == 150
    write("geometry.csv", data)
    (R / "diagnosis.json").write_text(json.dumps(diagnoses, indent=2))
    groups = {
        name: [a for a in data if a["arm"] == name]
        for name in dict.fromkeys(r["arm"] for r in data)
    }
    objectives = np.array(
        [
            [
                -mean(g, "improved"),
                mean(g, "corrupted"),
                -mean(g, "independent"),
                mean(g, "distance"),
                mean(g, "seconds"),
            ]
            for g in groups.values()
        ]
    )
    front = pareto(objectives)
    front2 = pareto(objectives[:, :4])
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for i, (k, g) in enumerate(groups.items()):

        def total(key, g=g):
            return sum(r[key] for r in g)

        lines.append(
            f"|{k}{' ★' if front[i] else ''}|{ci([r['delta'] for r in g])}|{mean(g, 'iid') * 100:.2f}|{total('corrupted')}|{total('improved')}|{total('kept')}|{total('l2')}|{total('l4')}|{mean(g, 'distance'):.4f}|{mean(g, 'seconds'):.4f}|"
        )
        x = total("corrupted")
        y = 100 * mean(g, "delta")
        ax.scatter(
            x,
            y,
            s=25 + total("improved") / 14,
            color="#157675" if front[i] else "#abb5bc",
            edgecolor="white",
        )
        if k in (
            "complete",
            "multi",
            "single",
            "hard",
            "keep_0.1",
            "keep_1",
            "combo_1_0.1_0",
            "targeted",
            "up_random",
            "projected",
        ):
            ax.annotate(
                k,
                (x, y),
                xytext=(
                    4,
                    6 if k not in ("targeted", "projected") else -14,
                ),
                textcoords="offset points",
                fontsize=8,
            )
    ax.axhline(0, color="gray", ls=":")
    ax.set(
        xlabel="New incorrect decisions over five Boolean cubes",
        ylabel="Independent accuracy change (pp)",
        title="Teal marks the five-objective frontier  ·  Size reflects corrections",
        xlim=(-90, 2700),
        ylim=(-5.8, 3.1),
    )
    fig.savefig(R / "front.png", dpi=160)
    lines.extend(
        [
            "",
            "Nondominated without time: "
            + ", ".join(k for k, v in zip(groups, front2) if v)
            + ".",
        ]
    )
    print(
        "Geometry",
        sum(a["seconds"] for a in data),
        "front",
        front.sum(),
        front2.sum(),
        "L3",
        sum(a["l3"] == "PROVED" for a in data),
    )
    images = []
    for folder in ("patch_v2", "patch_controls"):
        for f in sorted((A / folder).glob("*/done.json")):
            b = read(f)
            for row in b["rows"]:
                images.append(
                    {
                        "task": b["task"],
                        "kind": b["kind"],
                        "seed": b["seed"],
                        "n": len(b["selected"]),
                        "audit_s": b["audit"],
                        "parent": b["parent"],
                    }
                    | {k: v for k, v in row.items() if k != "curve"}
                )
    assert len(images) == 240
    write("images.csv", images)
    print(
        "Images",
        sum(i["seconds"] for i in images),
        "common audit",
        sum(
            i["audit_s"] for i in images if i["method"] in ("continued", "failure_pair")
        ),
    )
    lines.extend(
        [
            "",
            "## Image comparison",
            "",
            "Δ is paired against failure CE for the same five parents. Same counts identical edited codes to failure CE. Time excludes shared enumeration and dev evaluation.",
            "",
            "|Task|Net|Arm|IID %|Independent %|Reverse %|Δ reverse|Same|Mean fit s|",
            "|---|---|---|---:|---:|---:|---|---:|---:|",
        ]
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), sharex=True, layout="constrained")
    for ax, (task, kind) in zip(
        axes.flat,
        [("mnist", "mlp"), ("mnist", "cnn"), ("fashion", "mlp"), ("fashion", "cnn")],
    ):
        rows = [r for r in images if r["task"] == task and r["kind"] == kind]
        parent = {r["seed"]: r for r in rows if r["method"] == "failure"}
        for method in dict.fromkeys(r["method"] for r in rows):
            g = [r for r in rows if r["method"] == method]
            diff = [r["reverse"] - parent[r["seed"]]["reverse"] for r in g]
            same = (
                str(sum(r["same_failure"] for r in g))
                + "/"
                + str(sum(r["n"] for r in g))
                if method != "continued"
                else "—"
            )
            lines.append(
                f"|{task}|{kind}|{method}|{mean(g, 'iid') * 100:.2f}|{mean(g, 'independent') * 100:.2f}|{mean(g, 'reverse') * 100:.2f}|{ci(diff)}|{same}|{mean(g, 'seconds'):.2f}|"
            )
        names = [
            "error",
            "random_size",
            "occlusion_size",
            "verified",
            "contrast",
            "dependency",
            "hybrid",
            "failure_pair",
        ]
        for i, name in enumerate(names):
            g = [r for r in rows if r["method"] == name]
            xs = [100 * (r["reverse"] - parent[r["seed"]]["reverse"]) for r in g]
            ax.scatter(xs, i + np.linspace(-0.11, 0.11, 5), color="#137673", s=12)
            ax.plot([np.mean(xs)] * 2, [i - 0.24, i + 0.24], color="#c35328", lw=2)
        ax.axvline(0, color="gray", ls=":")
        ax.set(
            title=f"{task} · {kind.upper()}",
            yticks=range(len(names)),
            yticklabels=names,
        )
        ax.invert_yaxis()
        paired = {r["seed"]: r for r in rows if r["method"] == "failure_pair"}
        print(
            task,
            kind,
            "hybrid minus failure_pair",
            ci(
                [
                    r["reverse"] - paired[r["seed"]]["reverse"]
                    for r in rows
                    if r["method"] == "hybrid"
                ]
            ),
        )
    fig.supxlabel("Reversed accuracy relative to ordinary reversed-failure CE (pp)")
    fig.savefig(R / "patch.png", dpi=145)
    (R / "tables.md").write_text("\n".join(lines) + "\n")
    blind = []
    for f in sorted((A / "blind_v2").glob("*.json")):
        b = read(f)
        if b["kind"] == "digits":
            blind.append(
                {
                    k: b[k]
                    for k in (
                        "kind",
                        "seed",
                        "model",
                        "seconds",
                        "accuracy",
                        "shift",
                        "drift",
                    )
                }
            )
        else:
            blind.append(
                {k: b[k] for k in ("kind", "seed", "model", "seconds", "independent")}
                | {
                    k: mean(b["probes"], k)
                    for k in (
                        "size",
                        "hit",
                        "approx",
                        "random",
                        "violations",
                        "valid_flips",
                    )
                }
            )
    (R / "blind.json").write_text(json.dumps(blind, indent=2))
    print("Blind", sum(r["seconds"] for r in blind))
    print("Memory", len(history(A / "operators_v1").records))
    schemas = {
        name: {"role": role, "response": typ.model_json_schema()}
        for name, (role, typ) in REGISTRY.items()
    }
    (R / "contracts.json").write_text(
        json.dumps(
            {
                "request": Request.model_json_schema(),
                "budget": Budget.model_json_schema(),
                "proposal": Proposal.model_json_schema(),
                "tools": schemas,
            },
            indent=2,
        )
    )
    hashes = {
        str(f): digest(f.read_bytes())
        for sub in (
            "operators_v1",
            "patch_v2",
            "patch_controls",
            "geometry_v2",
            "blind_v2",
        )
        for f in (A / sub).rglob("*")
        if f.suffix in (".json", ".npz", ".jsonl")
    }
    (R / "hashes.json").write_text(json.dumps(hashes, indent=2))


if __name__ == "__main__":
    main()
