"""Descriptive paired estimates from charged development calls, no new inference."""

import json
import re
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from core import D, Meter, digits, load, write

ENG = ("vision", "tess")
MODES = ("fixed", "dtw")


def ci(rows):
    # Resample at document or speaker level, retaining all observations for a source.
    a = np.array(rows, dtype=float)
    idx = np.random.default_rng(4427).integers(len(a), size=(20000, len(a)))
    return np.round(
        [a.mean(), *np.quantile(a[idx].mean(1), [0.025, 0.975])], 5
    ).tolist()


def arithmetic():
    def parse(x):
        v = str(x).strip()
        if not re.fullmatch(r"-?(?:\d{1,3}(?:[.,]\d{3})+|\d+)", v):
            return None
        return int(digits(v)) * (-1 if v.startswith("-") else 1)

    out = []
    for j, g in enumerate(
        pq.read_table(D / "cord0.parquet", columns=["ground_truth"]).column(0)
    ):
        z = json.loads(g.as_py())["gt_parse"]
        sub = z.get("sub_total", {})
        t = z.get("total", {})
        row = {"id": j, "total": "unknown", "items": "unknown"}
        out.append(row)
        if not isinstance(t, dict) or not isinstance(sub, dict):
            continue
        ref = parse(t.get("total_price"))
        vals = [
            parse(sub.get(k, 0))
            for k in ("service_price", "tax_price", "discount_price")
        ]
        v = parse(sub.get("subtotal_price"))
        if v is None:
            continue
        if (
            ref is not None
            and None not in vals
            and set(sub)
            <= {"service_price", "tax_price", "discount_price", "subtotal_price"}
        ):
            service, tax, discount = vals
            row["total"] = (
                "match"
                if v + abs(service) + abs(tax) - abs(discount) == ref
                else "mismatch"
            )
            row["discount"] = "discount_price" in sub
        menu = z.get("menu", [])
        if isinstance(menu, dict):
            menu = [menu]
        prices = [parse(u.get("price")) for u in menu]
        if prices and None not in prices:
            row["items"] = "match" if sum(prices) == v else "mismatch"
    write("arithmetic", out)
    return {k: dict(Counter(r[k] for r in out)) for k in ("total", "items")}


def screen():
    s = Meter("speech", 256).rows
    groups: dict[tuple[str, str], dict[str, int]] = {}
    for key, v in s.items():
        j, i, n, m = key.split("/")
        groups.setdefault((j, i), {})[m + n] = int(v["pred"] == int(j))
    a = list(groups.values())
    speech = {}
    for m in MODES:
        speech[m] = {
            "clean": ci([q[m + "0"] for q in a]),
            "noise": ci([q[m + "1"] for q in a]),
            "lost": sum(q[m + "0"] > q[m + "1"] for q in a),
            "gained": sum(q[m + "0"] < q[m + "1"] for q in a),
            "change": ci([q[m + "1"] - q[m + "0"] for q in a]),
        }
    r = load("receipts")
    selected = [t for t in r if t["eligible"]]
    data = Meter("screen", 256).rows
    receipt: dict = {}
    ok: dict[str, list[int]] = {}
    for e in ENG:
        ok[e] = []
        counts: Counter[str] = Counter()
        for t in selected:
            v = data[f"{t['id']}/{e}/0"]
            ok[e].append(int(v["pred"] == t["ref"]))
            if not v["pred"]:
                counts["missing"] += 1
            elif v["pred"] == t["ref"]:
                counts["correct"] += 1
            else:
                counts["wrong"] += 1
                counts["other_amount"] += int(v["pred"] in t["alt"].values())
                counts["ref_seen"] += int(v["present"])
                counts["oracle_correct"] += int(t["oracle"])
        receipt[e] = {**counts, "accuracy": ci(ok[e])}
    receipt["paired"] = ci(np.array(ok["vision"]) - ok["tess"])
    receipt["both"] = sum(a * b for a, b in zip(ok["vision"], ok["tess"], strict=True))
    receipt["oracle"] = sum(t["oracle"] for t in selected)
    receipt["alternative_fields"] = sum(len(t["alt"]) > 1 for t in selected)
    receipt["nonunique_value"] = sum(
        list(t["alt"].values()).count(t["ref"]) > 1 for t in selected
    )
    return {"speech": speech, "receipt": receipt, "arithmetic": arithmetic()}


def formal():
    data = load("formal")
    result = {}
    curves = {}
    for e in ENG:
        a = [r for r in data if r["engine"] == e]
        counts: dict = {
            k: sum(len(r[k]) for r in a)
            for k in ("hits", "replay", "minimal", "local", "abstain")
        }
        counts["n"] = len(a)
        counts["nonempty"] = sum(bool(r["hits"]) for r in a)
        counts["yield"] = ci([int(bool(r["replay"])) for r in a])
        counts["policy"] = {
            k: sum(r["picks"].get(k) in r["replay"] for r in a)
            for k in (
                "minimal",
                "matched",
                "shortest",
                "uniform",
                "displacement",
                "area",
            )
        }
        result[e] = counts
        for k in a[0]["order"]:
            for n in (1, 4, 8, 15):
                found = [set(r["order"][k][:n]) & set(r["replay"]) for r in a]
                curves[f"{e}/{k}/{n}"] = {
                    "sources": sum(map(bool, found)),
                    "masks": sum(map(len, found)),
                    "identified": [r["id"] for r, v in zip(a, found, strict=True) if v],
                }
    write("curves", curves)
    return result


def extension():
    d = Meter("extension", 2000).rows
    by_engine = {}
    for e in ENG:
        a = [v for v in load("formal") if v["engine"] == e]
        cases = []
        for r in a:
            pre = f"{r['id']}/{e}/"
            truth = d[pre + "-1"]["pred"]
            flags = []
            for m in range(20):
                key = pre + str(m)
                v = d[key]
                if "error" in v:
                    label = "error"
                elif not v["pred"]:
                    label = "absent"
                elif v["pred"] == truth:
                    label = "correct"
                elif v["pred"] == d[key + "/r"].get("pred"):
                    label = "wrong"
                else:
                    label = "unstable"
                flags.append(label)
            cases.append(flags)
        info = {}
        for name, lo, hi in [("white", 0, 8), ("copy", 8, 16), ("lossy", 16, 20)]:
            info[name] = {
                **Counter(v for c in cases for v in c[lo:hi]),
                "sources": sum("wrong" in c[lo:hi] for c in cases),
            }
        info["stamp_effect"] = ci(
            [(c[8:16].count("wrong") - c[:8].count("wrong")) / 8 for c in cases]
        )
        by_engine[e] = info
    return by_engine


if __name__ == "__main__":
    out = screen()
    out["formal"] = formal()
    out["extension"] = extension()
    out["cost"] = {}
    for name, cap in [
        ("screen", 256),
        ("speech", 256),
        ("tables", 1000),
        ("extension", 2000),
    ]:
        z = Meter(name, cap)
        assert len(z.rows) == z.count <= cap
        out["cost"][name] = [z.count, round(sum(v["wall"] for v in z.rows.values()), 3)]
    write("summary", out)
    print(out)
