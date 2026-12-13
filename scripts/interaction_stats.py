"""Recompute Stage A gate from integer counts. No checkpoint access."""

import csv

import iteration_audit
import numpy as np
from interaction_audit import DEN, PP
from interaction_plan import OUT, PLAN, rng
from iteration_audit import read, save
from utility_train import ARCHS

from reasonforge.core import digest
from reasonforge.memory import atomic

HALF = DEN // 200


def rows(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def diamond(a, b, c, d):
    i = d - b - c + a
    gains = [b - a, c - a, d - c, d - b]
    return {
        "I": i * PP,
        "units": i,
        "positive": int(i > 0),
        "negative": int(i < 0),
        "tie": int(i == 0),
        "weak_DR": int(i <= 0),
        "large_pos": int(i > HALF),
        "large_neg": int(i < -HALF),
        "large": int(abs(i) > HALF),
        "nonmonotone": int(min(gains) < 0),
        "drop": int(min(gains) < -HALF),
        "rescue": int(max(b, c) <= a and d - a > HALF),
        "harm": int(min(b, c) >= a and d - a < -HALF),
        "joint": (d - a) * PP,
        **{
            k: t * PP
            for k, t in zip(("x", "y", "x_after_y", "y_after_x"), gains, strict=True)
        },
    }


def factorial(s):
    r, n, rp, np_ = [
        s[k]
        for k in (
            "repeat_standard",
            "new_standard",
            "repeat_projected",
            "new_projected",
        )
    ]
    return {
        "standard": (n - r) * PP,
        "projected": (np_ - rp) * PP,
        "repeat_effect": (rp - r) * PP,
        "new_effect": (np_ - n) * PP,
        "D": (n - r - np_ + rp) * PP,
    }


def gate(early_late, matched):
    qualifying = sorted(
        s for s, v in early_late.items() if any(abs(k) > HALF for k in v)
    )
    return {
        "A1_blocks": len(early_late),
        "A2_blocks": len(matched),
        "qualifying": qualifying,
        "negative_only": bool(qualifying)
        and not any(k > HALF for v in early_late.values() for k in v),
        "propose_B": len(early_late) >= 8
        and len(matched) >= 8
        and len(qualifying) >= 4,
    }


def describe(v, draws):
    lo, hi = np.quantile(v[draws].mean(1), [0.025, 0.975])
    return {
        "mean": float(v.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "plus": int((v > 0).sum()),
        "minus": int((v < 0).sum()),
        "ties": int((v == 0).sum()),
        "min": float(v.min()),
        "median": float(np.median(v)),
        "max": float(v.max()),
    }


def main():
    for file, h in read(OUT / "audit.json").items():
        assert digest((OUT / file).read_bytes()) == h
    data, pairs, steps = map(rows, ["scores", "pairs", "steps"])
    diamonds = []
    factors = []
    blocks = []
    late: dict[int, list[int]] = {}
    for p in read(PLAN)["parents"]:
        seed = p["seed"]
        arch = ARCHS[p["depth"]]
        key = {"seed": seed, "arch": arch}

        def group(records, seed=seed, arch=arch):
            return [v for v in records if int(v["seed"]) == seed and v["arch"] == arch]

        s = {v["name"]: int(v["units"]) for v in group(data)}
        assert len(s) == 14
        x, y, *_ = p["A1"]
        block = dict(key)
        for context, names in [
            ("early", ["empty", "x", "y", "xy"]),
            ("late", ["R", "Rx", "Ry", "Rxy"]),
        ]:
            d = diamond(*(s[k] for k in names))
            diamonds.append(
                {
                    **key,
                    "context": context,
                    "x_id": x,
                    "y_id": y,
                    "same_class": int(p["classes"][x] == p["classes"][y]),
                    "same_source": int(p["pool"][x][0] == p["pool"][y][0]),
                    **d,
                }
            )
            block.update({context + "_" + k: v for k, v in d.items() if k != "units"})
        late.setdefault(seed, []).append(d["units"])
        block["late_minus_early"] = (diamonds[-1]["units"] - diamonds[-2]["units"]) * PP
        z = factorial(s)
        pair = {v["name"]: v for v in group(pairs)}
        for k in (
            "sources",
            "wrong_margin",
            "anchor_margin",
            "cosine",
            "predicted_pp",
            "singleton_pp",
        ):
            z["delta_" + k] = float(pair["new_standard"][k]) - float(
                pair["repeat_standard"][k]
            )
        assert z["delta_sources"] == 1
        for label in ("new", "repeat"):
            t = [v for v in group(steps) if v["name"] == label + "_projected"]
            assert len(t) == 40
            z[label + "_active"] = sum(v["active"] == "True" for v in t)
        factors.append({**key, **z})
        blocks.append({**block, **z})
    assert all(len(x) == 2 for x in late.values()) and len(late) == 12
    decision = gate(late, {v["seed"] for v in factors})
    draws = rng(0, 0, 90).integers(12, size=(50000, 12))
    output: dict[str, dict] = {
        k: {} for k in ("paired", "original", "deep", "deep_minus_original")
    }
    seeds: list[dict[str, float]] = [{"seed": s} for s in late]
    for k in blocks[0]:
        if k in ("seed", "arch"):
            continue
        a, b = np.array([r[k] for r in blocks], float).reshape(-1, 2).T
        for label, v in zip(output, [(a + b) / 2, a, b, b - a], strict=True):
            output[label][k] = describe(v, draws)
        for seedrow, v in zip(seeds, (a + b) / 2, strict=True):
            seedrow[k] = float(v)
    q = output["paired"]
    decision["conflict_relief"] = (
        q["standard"]["mean"] > 0
        and q["D"]["lo"] > 0
        and q["repeat_active"]["mean"] > 0
        and q["repeat_effect"]["mean"] > 0
    )
    decision["monotone_submodular_ruled_out"] = any(
        r["positive"] or r["nonmonotone"] for r in diamonds
    )
    iteration_audit.OUT = OUT
    for name, records in [
        ("diamonds", diamonds),
        ("factorial", factors),
        ("seeds", seeds),
    ]:
        save(name, records)
    atomic(OUT / "statistics.json", output)
    atomic(OUT / "decision.json", decision)
    print(decision)


if __name__ == "__main__":
    main()
