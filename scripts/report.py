import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from audit import audit

root = Path("artifacts/pilot_v1")
out = Path("results/pilot")
rows = audit(root)
assert sum(r["method"] == "I0" for r in rows) == 20
manifest = json.loads((root / "manifest.json").read_text())
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
(out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def count(group, key):
    return dict(Counter(i[key] for i in group))


def mean(group, key):
    return np.mean([r[key] for r in group]) * 100


lines = [
    "# ReasonForge • first development pilot",
    f"Frozen at `{manifest['commit']}`. [Protocol](../../docs/decisions/001-pilot.md) · [Run manifest](manifest.json) · [Full metrics and SHA-256 hashes](rows.jsonl) · [Discovery](discovery.md)",
    "## Findings",
    "On D0, witness CE broke the selected reason on all five planted parents. Every one introduced at least one new failing development source. Consistency passed on two of three eligible planted D1 parents. Two additional planted D1 seeds lacked valid transplants. The estimates below condition on eligibility.",
    "One clean D1 parent also yielded edited errors. A confirmed error on an edit need not indicate a planted shortcut. The experiment did not establish spontaneous learning of an isolated three-pixel rule.",
    "## Paired comparisons",
    "I0 frozen, I1 continued training, I2 random feasible edits, I3 witness CE, I4 targeted flips, I5 gradient penalty, I6 logit consistency. Percentages are development accuracy. Each row compares only with its own parents. SD and 95% percentile intervals describe paired independent-shift differences in percentage points over seeds (10,000 draws with replacement, fixed split). Singletons have no uncertainty estimate. Small exploratory samples, no population or final-test inference.",
    "![Paired changes](changes.png)",
    "|Task|Arm|n|IID|Independent|Reverse|Worst group|Δ independent ± SD [CI]|Refuted|Accepted|",
    "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
]
rng = np.random.default_rng(44)
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
for name in ("D0", "D1"):
    for clean in (False, True):
        group = [r for r in rows if r["dataset"] == name and r["clean"] == clean]
        base = {r["seed"]: r for r in group if r["method"] == "I0"}
        for i in range(7):
            arm = f"I{i}"
            g = [r for r in group if r["method"] == arm]
            if not g:
                continue
            delta = np.array(
                [(r["independent"] - base[r["seed"]]["independent"]) * 100 for r in g]
            )
            interval = f"{delta.mean():+.2f}"
            if len(g) > 1 and i:
                lo, hi = np.percentile(
                    rng.choice(delta, (10000, len(g))).mean(1), [2.5, 97.5]
                )
                interval += f" ± {delta.std(ddof=1):.2f} [{lo:+.2f}, {hi:+.2f}]"
            if not i:
                interval = "—"
            if not clean and i:
                ax = axs[int(name[-1])]
                ax.scatter(i + np.linspace(-0.1, 0.1, len(g)), delta, color="#147a84")
                ax.plot([i - 0.25, i + 0.25], [delta.mean()] * 2, color="#bd491d", lw=2)
                ax.set(
                    title=f"{name} planted · {len(g)} seeds",
                    xticks=range(1, 7),
                    xticklabels=[f"I{k}" for k in range(1, 7)],
                )
            lines.append(
                f"|{name} {'clean' if clean else 'planted'}|{arm}|{len(g)}|"
                + "".join(
                    f"{mean(g, k):.2f}|"
                    for k in ("iid", "independent", "reverse", "worst")
                )
                + f"{interval}|{count(g, 'status').get('REFUTED', 0)}|{count(g, 'decision').get('ACCEPTED', 0)}|"
            )
for ax in axs:
    ax.axhline(0, color="gray", ls=":", lw=1)
axs[0].set_ylabel("Independent accuracy change (pp)")
fig.suptitle("Each dot is a paired seed. Orange lines show means.")
fig.savefig(out / "changes.png", dpi=160)

discovery = [
    "# Extraction and diagnosis",
    "R0 selected coordinates, R1 minimum (null if unresolved), R2 enumeration count and completeness. Comparator sufficiency P means proved, R means refuted. Oracle uses planted coordinates even for clean controls. Last columns count confirmed edits, invalid or unchanged attempts, prediction flips on random and targeted edits (C2).",
    "|Run|R0|R1|R2|Occlusion / random / oracle|Mask hits|Edits|Failed|Random flips|Target flips|",
    "|---|---|---|---|---|---|---|---|---|---|",
]
seconds = 0
all_queries = []
files = {}
examples = []
for path in sorted(root.glob("D*/done.json")):
    p = path.parent
    done = json.loads(path.read_text())
    files[p.name] = done["hashes"]
    seconds += done["duration"]
    e = json.loads((p / "evidence.json").read_text())
    all_queries.extend(e["queries"])
    for r in done["rows"]:
        all_queries.extend(
            json.loads((p / (r["method"] + ".json")).read_text())["queries"]
        )
    f = e["family"]
    b = e["comparators"]
    selected = next(a for a in e["discovery"] if a["sample"] == e["sample"])
    flips = done["rows"][0]["flip_counts"]
    control = " / ".join(
        b[k]["result"]["status"][0] for k in ("occlusion", "random", "oracle")
    )
    discovery.append(
        f"|{p.name}|{e['S']}|{e['minimum']}|{len(f['minimal'])} ({f['complete']})|{control}|{b['oracle']['overlap']}|{len(e['witnesses'])}|{len(selected['attempts']['failed'])}|{flips['I2']}|{flips['I4']}|"
    )
    if e["witnesses"] and "planted" in p.name:
        examples.append(
            {
                "run": p.name,
                "sample": e["sample"],
                "S": e["S"],
                "class": e["class"],
                "instance": e["x"],
                "witness": e["witnesses"][0],
            }
        )
(out / "discovery.md").write_text(
    "\n\n".join(discovery[:2]) + "\n\n" + "\n".join(discovery[2:]) + "\n"
)
(out / "examples.json").write_text(json.dumps(examples, indent=2))
(out / "hashes.json").write_text(json.dumps(files, indent=2))
example = next(a for a in examples if a["run"].startswith("D1"))
w = example["witness"]
fig, axes = plt.subplots(1, 3, figsize=(9, 3.4), layout="constrained")
for ax, key, title in zip(
    axes,
    ["instance", "original", "modified"],
    ["Reason literals", "Source", "Transplant"],
):
    x = example[key] if key == "instance" else w[key]
    ax.imshow(np.array(x).reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
    for k in example["S"] if key == "instance" else w["mask"]:
        ax.add_patch(
            plt.Rectangle(
                (k % 8 - 0.45, k // 8 - 0.45), 0.9, 0.9, fill=False, ec="#ed6415", lw=2
            )
        )
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle(
    f"{example['run']} · true label {w['truth']} on both edits · predictions {w['prediction']}"
)
fig.savefig(out / "edit.png", dpi=160)
lines += [
    "## Verification and replay",
    f"All {len(rows)} saved checkpoints reloaded and replayed. Finite target status counts {count(rows, 'status')}. The original claim is sufficiency, so REFUTED breaks it. Identity preprocessing, dyadic weights and biases in units of 1/256, exact checked int64 accumulation and first-class ties. {sum(r['disagreement'] for r in rows)} PyTorch versus dyadic disagreements across all checkpoint–assignment pairs. No float proof claimed.",
    f"D0 covers all 4,096 inputs. D1 covers the 9,600 feasible images only. Separate D1 full binary box Z3 results {count([r for r in rows if r['dataset'] == 'D1'], 'box')} with 500 ms solver limits. UNKNOWN stays unresolved. Finite calls including extraction and deletion rechecks {count(all_queries, 'status')}. Summed trial wall time {seconds:.1f} s on CPU. No paid calls.",
    "![Actual edited example](edit.png)",
    "Orange marks the fixed literals on the left and changed pixels on the other panels. [Witness lineage](examples.json) · [Artifact hashes](hashes.json). Local full traces are under `artifacts/pilot_v1/<run>/`. Per-arm JSON includes curves and replays. Prediction drift, group counts, precision, recall and newly failing source IDs are in rows.jsonl.",
    "## Redundant cues",
    "The [F2 follow-up](../../docs/decisions/002-redundancy.md) refuted the selected reason in five of five repairs. Both codes still had paired dependence witnesses on all five checkpoints. Joint overlap went from 50/50 to 49/50 audit reasons. This shows persistence. It does not establish migration. [Seed results](../f2.log).",
    "## Next questions",
    "Does balancing witness labels reduce the new D0 failures? How much of the D1 effect survives multiple deletion orders and new source splits? Can a constrained head update retain all previously stable sources? Compare oracle and random masks for I5 before attributing its results to localization.",
    "## Seed results",
    "Accuracies in percent. Corrected counts refer to the training witnesses. New counts measure previously robust development sources that now fail. IDs are checkpoint hash prefixes.",
    "|Task|Seed|Arm|IID|Independent|Reverse|Worst|Corrected|New|Finite|Decision|ID|",
    "|---|---|---|---|---|---|---|---|---|---|---|---|",
]
for r in rows:
    lines.append(
        f"|{r['dataset']} {'clean' if r['clean'] else 'planted'}|{r['seed']}|{r['method']}|"
        + "".join(
            f"{100 * r[k]:.2f}|" for k in ("iid", "independent", "reverse", "worst")
        )
        + f"{r['corrected']}/{r['witnesses']}|{len(r['new_failures'])}|{r['status']}|{r['decision']}|{r['model'][:12]}|"
    )
(out / "report.md").write_text(
    "".join(s + ("\n" if s.startswith("|") else "\n\n") for s in lines)
)
