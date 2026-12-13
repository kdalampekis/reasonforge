"""Descriptive audit from frozen tables alone. No model or search calls."""

import csv
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "reproduction"


def read(name: str) -> list[dict[str, str]]:
    with (DATA / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def main() -> None:
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rows = read("anchors")
    audit = read("audit")
    sizes = read("sizes")
    assert len(rows) == len(audit) == 640 and len(sizes) == 1920
    result = []
    for arch in ("deep", "original"):
        block = [r for r in rows if r["arch"] == arch]
        assert len(block) == 320
        for seed in range(101, 121):
            group = [r for r in block if int(r["seed"]) == seed]
            assert len(group) == len({int(r["source"]) % 256 for r in group}) == 16
        print(
            arch,
            "eligible sources sampled",
            len({int(r["source"]) % 256 for r in block}),
        )
        for arm in ("minimal", "matched"):
            hits = []
            masks = set()
            for r in block:
                start = int(r["source"])
                pair = [start ^ int(r[k]) for k in ("minimal", "matched") if r[k]]
                assert not pair or (
                    len(pair) == 2
                    and 1 <= pair[0].bit_count() == pair[1].bit_count() <= 3
                )
                mask = start ^ int(r[arm]) if r[arm] else 0
                assert int(r[arm + "_hit"]) == int(bool(mask) and mask & 255 == 0)
                if r[arm + "_hit"] == "1":
                    hits.append(r)
                    masks.add(mask)
            result.append(
                [
                    arch,
                    arm,
                    len(block),
                    len(hits),
                    len({r["seed"] for r in hits}),
                    len({int(r["source"]) % 256 for r in hits}),
                    len({r["source"] for r in hits}),
                    len(masks),
                    len({(r["source"], r[arm]) for r in hits}),
                ]
            )
        a = [r for r in audit if r["arch"] == arch]
        for k in ("expected", "reference", "matched_minimal", "same"):
            print(k, float(sum(Q(r[k]) for r in a)))
        for k in ("1", "2", "3"):
            sub = [r for r in sizes if r["arch"] == arch and r["k"] == k]
            print(
                k,
                sum(0 < int(r["M"]) < int(r["F"]) for r in sub),
                float(sum(Q(r["gap"]) for r in sub) / 20),
            )
    with (HERE / "coverage.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "architecture",
                "policy",
                "slots",
                "hits",
                "parents_hit",
                "sources_hit",
                "anchors_hit",
                "hit_masks",
                "anchor_target_pairs",
            ]
        )
        w.writerows(result)


if __name__ == "__main__":
    main()
