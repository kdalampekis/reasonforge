import csv
import json
import sys
from pathlib import Path

import numpy as np
from full import lattice, minimal, score

d = Path(sys.argv[1])
a = d.parent / "archive-1"
with np.load(a / "census.npz") as z:
    masks = z["masks"]
    records = []
    for r, (pred, v, raw) in zip(
        csv.DictReader((a / "audit.csv").open()), z["tables"], strict=True
    ):
        g, h = lattice(masks, pred, 14)
        o = score(g, set(map(int, masks[v == 1])), True, 14)
        from fractions import Fraction

        assert abs(o["Mmin"] - float(Fraction(r["expected"]))) < 1e-12
        assert abs(o["MU"] - float(Fraction(r["reference"]))) < 1e-12
        assert not o["lost"]
        records.append({**r, **o, "digest": h})
(d / "archived.json").write_text(json.dumps(records))
for arch in ("deep", "original"):
    b = [r for r in records if r["arch"] == arch]
    for key in [
        "Kmin",
        "KU",
        "Kstable",
        "H1",
        "H2",
        "Mmin",
        "MU",
        "FU",
        "short",
        "Mstable",
    ]:
        print(arch, key, sum(r[key] for r in b) / 20)
for f, valid, target in [
    ({1, 2}, {1}, (0.5, 0.5)),
    ({1, 3}, {1}, (1.0, 0.5)),
    ({1, 3, 6}, {1, 2, 3}, (0.5, 2 / 3)),
    ({1, 3}, {3, 4, 7}, (0.0, 0.5)),
]:
    m = minimal(f)
    assert m == {
        x for x in f if not any(y in f and y & x == y and x != y for y in range(8))
    }
    assert (len(m & valid) / len(m), len(f & valid) / len(f)) == target
    print("fixture", sorted(f), sorted(m), sorted(valid), target)
