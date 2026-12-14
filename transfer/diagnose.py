import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from learning.formal import reasons


def audit(out):
    q = np.arange(256)
    y = ((q & 3 == 3) | (q & 12 == 12)).astype(int)
    out.mkdir()
    stats: Counter = Counter()
    arms = ["one", "two", "union", "complete", "necessary", "verified"]
    with (out / "slots.csv").open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "parent",
                "slot",
                "anchor",
                "donor",
                "wantExit",
                "chosen",
                "cause",
                "witness",
                "menu",
                "fixed",
                "semantic",
                "free",
                "actualMenu",
                "actualFixed",
                "actualSemantic",
                "actualFree",
                "sr",
                "nr",
                "oneLoss",
                "twoLoss",
                "unionLoss",
                "boundaryGap",
            ]
            + arms
        )
        for d in sorted(Path("artifacts/learning/pilot1").iterdir()):
            a = dict(np.load(d / "train.npz"))
            menus = json.loads((d / "menus.json").read_text())
            fam = json.loads((d / "parent.json").read_text())
            tables = np.load(d / "parent.npy") > 0
            for j, i in enumerate(a["x"]):
                tag = i >> 8
                pred = tables[sorted(a["tags"][:4]).index(tag)]
                x = i % 256
                s, n = fam[j]
                assert (s, n) == reasons(pred, x)
                assert pred[x] == y[x]
                edits = q ^ x
                keep = (edits[:, None] & s) == 0
                R = keep.any(1)
                outside = ~R
                assert np.array_equal(
                    outside, ((edits[:, None] & np.array(n, dtype=int)) == n).any(1)
                )
                flip = pred != pred[x]
                assert not (flip & R).any()
                info = [(R & ~keep[:, :k].any(1)).sum() for k in (1, 2)] + [
                    (R & ~keep.all(1)).sum(),
                    (outside & ~flip).sum(),
                ]
                for slot in (2 * j, 2 * j + 1):
                    src, *ms = menus[slot]
                    donor = a["x"][src] % 256
                    target = y[donor]
                    want = int(pred[x] == target)
                    menu = np.array(ms) ^ x
                    fixed = (q & 15) == (donor & 15)
                    assert set(menu) == set(
                        q[fixed & (np.bitwise_count(edits & 240) == 1 + j % 3)]
                    )
                    wanted = outside == want
                    useful = pred != target
                    pools = [np.isin(q, menu), fixed, y == target, q >= 0]
                    counts = [int((wanted & p).sum()) for p in pools]
                    errors = [int((useful & p).sum()) for p in pools]
                    level = next((k for k, v in enumerate(counts) if v), 4)
                    cause = ["available", "operator", "donor", "semantic", "logical"][
                        level
                    ]
                    witness = int(q[pools[level] & wanted][0]) if level < 4 else -1
                    chosen = [int(a[k][slot, 0] % 256) for k in arms]
                    assert chosen[3] == menu[np.argmax(wanted[menu])]
                    assert chosen[5] == menu[np.argmax(useful[menu])]
                    assert want == a["complete"][slot, 9]
                    stats[cause, want] += 1
                    w.writerow(
                        [
                            d.name,
                            slot,
                            x,
                            donor,
                            want,
                            chosen[3],
                            cause,
                            witness,
                            *counts,
                            *errors,
                            len(s),
                            len(n),
                            *info,
                            *chosen,
                        ]
                    )
    assert (
        sum(stats.values()) == 4096
        and sum(v for (k, _), v in stats.items() if k != "available") == 2515
    )
    print(stats)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
