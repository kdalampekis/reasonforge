"""Descriptive diagnostics after unblinding. Reuse only saved tables."""

from pathlib import Path

import numpy as np

from transfer.diagnostics import coverage
from transfer.summary import load, save


def diagnostic(panel, root):
    rows = []
    avail = []
    bycore = []
    for d in sorted(root.iterdir()):
        seed, t, arch = map(int, d.name.split("-"))
        a = dict(np.load(d / "inputs.npz"))
        ev = load(d, "evidence")
        before = a["z"] > 0
        groups: list = [[], [], []]
        for j, r, bad, n in ev["terms"]:
            i = a["x"][j]
            q = np.arange(256) + i // 256 * 256
            region = q[((q ^ i) & r) == 0]
            if bad:
                region = region[a["y"][region] != before[i]]
            groups[int(bool(bad))].append(region)
        for i in a["x"]:
            groups[2].append(np.arange(16) * 16 + (i & ~240))
        for arm, item in load(d, "changes").items():
            if arm not in [
                "random",
                "two",
                "complete",
                "interact",
                "legit",
                "shuffle",
                "combo",
                "direct",
                "joint",
                "defect",
                "oracle",
                "region",
                "hidden",
                "rel",
                "group",
                "verified",
                "psdd",
            ]:
                continue
            support = (
                set(range(len(before)))
                if arm == "oracle"
                else set(np.flatnonzero(a[item["policy"]]))
                if item["kind"] == "weight"
                else set(a[item["policy"]].ravel())
            )
            active = {
                "legit": [0],
                "shuffle": [0],
                "combo": [0],
                "joint": [0, 1],
                "defect": [1],
                "direct": [2],
            }.get(arm, [])
            data = [g for k in active for g in groups[k]]
            if arm == "shuffle":
                data = (
                    load(d, "shuffle_bins")
                    if (d / "shuffle_bins.json").exists()
                    else load(root.parent / "restored", d.name)
                )
            hinge = sum(
                bool(np.min(abs(a["z"][g])) < 1 or np.any(before[g] != a["y"][g]))
                for g in data
            )
            total = support | {int(q) for g in data for q in g}
            rows.append(
                [
                    seed,
                    t,
                    arch,
                    arm,
                    len(support),
                    len(total),
                    len(total - set(a["x"])),
                    len(data),
                    hinge,
                ]
            )
        for j, i in enumerate(a["x"]):
            q = np.arange(256) + i // 256 * 256
            s, n = ev["family"][j]
            if panel.name == "pilot":
                for suffix in ("", "Local"):
                    eligible = (q != i) & (
                        (((q ^ i) & 15) == 0) | (a["y"][q] != a["y"][i])
                    )
                    if suffix:
                        eligible &= np.bitwise_count((q ^ i) >> 4) <= 1
                    menu = q[eligible]
                    chosen = a["complete" + suffix][j]
                    stats = coverage(
                        menu ^ i, s, n, [int(np.where(menu == v)[0][0]) for v in chosen]
                    )
                    avail.append(
                        [
                            seed,
                            t,
                            arch,
                            j,
                            suffix or "full",
                            *stats,
                            int(np.sum(before[chosen] != a["y"][chosen])),
                        ]
                    )
        test = dict(np.load(d / "eval.npz"))
        for c in range(16):
            ids = np.where(a["x"] % 16 == c)[0]
            pairs = (test["ids"] % 16) == c
            lengths = [len(ev["family"][j][0]) for j in ids]
            delta = np.mean(
                ((test["complete"][pairs] > 0) == test["labels"][pairs]).astype(float)
                - ((test["two"][pairs] > 0) == test["labels"][pairs]).astype(float)
            )
            bycore.append(
                [
                    seed,
                    t,
                    arch,
                    c,
                    sum(k > 2 for k in lengths),
                    np.mean(a["complete"][ids] != a["two"][ids]),
                    delta * 100,
                ]
            )
    save(
        panel,
        "constraints",
        "seed task arch arm correctiveSupport supportWithConstraints novelPoints penalties activeAtStart",
        rows,
    )
    save(
        panel,
        "core",
        "seed task arch core trainAnchorsOverTwo changedFraction pp",
        bycore,
    )
    if avail:
        save(
            panel,
            "conditional",
            "seed task arch j menu sr S nr N joint J errorCount",
            avail,
        )


if __name__ == "__main__":
    for name, k in [("pilot", "p1"), ("independent", "ind1")]:
        diagnostic(Path("transfer/" + name), Path("artifacts/transfer/" + k))
