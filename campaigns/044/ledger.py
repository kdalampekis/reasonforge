"""Reconcile saved calls, prefix cost curves and aggregate results. No new queries."""

import csv
import json
from collections import Counter
from pathlib import Path

from core import Meter, O, load, write
from formal import evaluate


def main():
    docs = load("receipts")
    rows = Meter("tables", 1000).rows
    extension = Meter("extension", 2000).rows
    screen = Meter("screen", 256).rows
    speech = Meter("speech", 256).rows
    curves = []
    for r in load("formal"):
        i, e = r["id"], r["engine"]
        copy = evaluate(docs[i], e, rows)
        assert all(copy[k] == v for k, v in r.items() if k != "formal_seconds")
        prefix = f"{i}/{e}/"
        assert (
            rows[prefix + "0"]["pred"]
            == extension[prefix + "-1"]["pred"]
            == screen[prefix + "0"]["pred"]
            == docs[i]["ref"]
        )
        for policy, order in r["order"].items():
            for k in (1, 4, 8, 15):
                hits = [j for j in order[:k] if j in r["replay"]]
                elapsed = sum(rows[prefix + str(m)]["wall"] for m in [0, *order[:k]])
                audit = sum(rows[prefix + "r" + str(m)]["wall"] for m in hits)
                curves.append(
                    {
                        "engine": e,
                        "id": i,
                        "order": policy,
                        "prefix": k,
                        "source_hit": int(bool(hits)),
                        "hit_masks": len(hits),
                        "base_calls": k + 1,
                        "replay_calls": len(hits),
                        "base_seconds": elapsed,
                        "replay_seconds": audit,
                    }
                )
    with (O / "prefix-costs.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(curves[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(curves)
    for k, row in screen.items():
        if k.endswith("/1"):
            assert row["pred"] == screen[k[:-1] + "0"]["pred"]
    assert len(docs) == 200 and len({t["group"] for t in docs if t["eligible"]}) == 93
    for k, row in extension.items():
        if k.endswith("/r"):
            assert row["pred"] == extension[k[:-2]]["pred"]
    changes: Counter[str] = Counter()
    for k, row in speech.items():
        a, b, n, m = k.split("/")
        if n == "1":
            changes[m] += int(row["pred"] != speech[f"{a}/{b}/0/{m}"]["pred"])
    wrong = [(k, r) for k, r in rows.items() if "/r" in k]
    write(
        "checks",
        {
            "changed_speech": dict(changes),
            "reference_token": sum(v["present"] for k, v in wrong),
            "distinct_doc_error": len({(k.split("/")[0], v["pred"]) for k, v in wrong}),
            "alternative_match": sum(
                v["pred"] in docs[int(k.split("/")[0])]["alt"].values()
                for k, v in wrong
            ),
        },
    )
    report = Path("campaigns/044/report.md").read_text()
    for letter, count in (("E", 30), ("H", 20)):
        assert all(report.count(f"|{letter}{i:02d}|") == 1 for i in range(1, count + 1))
    assert len(json.loads((O / "formal.json").read_text())) == 31


if __name__ == "__main__":
    main()
