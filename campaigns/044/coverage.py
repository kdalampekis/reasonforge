"""Post-screen diagnostics from existing observations only. No inference."""

import json
from collections import Counter

from analysis044 import ENG, ci
from core import A, Meter, load, pad, sha, write
from PIL import Image


def main():
    extension = Meter("extension", 2000).rows
    receipts = load("receipts")
    inputs = set()
    pad_hits = set()
    white_hits = set()
    white = set()
    counts: Counter[str] = Counter()
    for row in load("formal"):
        i, e = row["id"], row["engine"]
        path = f"{i}/{e}/"
        a = Image.open(A / f"{i}.png")
        assert sha(a.tobytes()) == receipts[i]["pixel"]
        for m in range(1, 16):
            b = pad(a, m)
            key = (i, e, sha(str(b.size).encode() + b.tobytes()))
            inputs.add(key)
            if m in row["hits"]:
                pad_hits.add(key)
        for m in range(8):
            v = extension[path + str(m)]
            key = (i, e, v["input"])
            white.add(key)
            if v["pred"] and v["pred"] != receipts[i]["ref"]:
                assert v["pred"] == extension[path + str(m) + "/r"]["pred"]
                white_hits.add(key)
        for m in range(16, 20):
            v = extension[path + str(m)]
            k = ["blur", "contrast", "shear", "noise"][m - 16]
            counts[
                k
                + "_"
                + (
                    "absent"
                    if not v["pred"]
                    else "right"
                    if v["pred"] == receipts[i]["ref"]
                    else "wrong"
                )
            ] += 1
    report: dict = {
        "overlap": len(inputs & white),
        "overlap_wrong": len(pad_hits & white_hits),
        "total_unique": len(inputs | white),
        "wrong_unique": len(pad_hits | white_hits),
        "lossy_counts": dict(counts),
    }
    for e in ENG:
        group = [t for t in load("formal") if t["engine"] == e]
        obs = []
        for t in group:

            def hit(name, t=t):
                return int(bool(set(t["order"][name][:4]) & set(t["replay"])))

            obs.append(hit("cardinality") - hit("uniform"))
        report[e] = {
            "paired_four": ci(obs),
            "plus": obs.count(1),
            "minus": obs.count(-1),
        }
    records = []
    for name, cap in [
        ("screen", 256),
        ("speech", 256),
        ("tables", 1000),
        ("extension", 2000),
    ]:
        z = Meter(name, cap)
        with z.path.open() as f:
            events = list(map(json.loads, f))
        assert len(events) == 2 * len(z.rows) == 2 * z.count <= 2 * cap
        assert all(
            x["begin"] == y["key"] and "error" not in y
            for x, y in zip(events[::2], events[1::2], strict=True)
        )
        records.append(z.count)
    report["total_calls"] = sum(records)
    report["upper_charge"] = sum(records[:2]) + 6 * sum(records[2:])
    assert report["upper_charge"] <= 36512
    write("coverage", report)
    print(report)


if __name__ == "__main__":
    main()
