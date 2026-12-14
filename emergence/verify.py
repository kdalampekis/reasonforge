import csv
import hashlib
import json
import sys

import numpy as np
import torch

from emergence.analysis import read
from emergence.study import EPOCHS, OUT, ROOT, I, Net, design, gate, tables


def main():
    files = sorted([*ROOT.glob("*/*"), *OUT.glob("*.csv")])
    digest = "".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f) + "\n" for f in files
    )
    manifest = OUT / "manifest.sha256"
    with (OUT / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (OUT / "gate.csv").open() as f:
        assert list(csv.DictReader(f)) == [
            {k: str(v) for k, v in r.items()} for r in gate(rows)
        ]
    p = read("patches")
    assert len(p) == 96 * 2 * 24 * 13
    m = Net()
    n = 0
    for law in range(1, 5):
        for k in range(24):
            seed, _y, tr, _v = design(law, k)
            d = ROOT / str(seed)
            log = json.loads((d / "audit.json").read_text())
            for t in EPOCHS:
                m.load_state_dict(torch.load(d / f"{t}.pt", weights_only=True))
                hs, qs = tables(m)
                b = log[str(t)]
                for j, (h, q) in enumerate(zip(hs, qs, strict=True)):
                    assert np.array_equal(h, b["h"][j]) and np.array_equal(q, b["q"][j])
                    for name, dom in [
                        ("observed", h[tr]),
                        ("reachable", h),
                        ("full", I),
                    ]:
                        book = b[str(j) + name]
                        assert sorted(map(int, book)) == np.unique(h[tr]).tolist()
                        for a, (s, c) in book.items():
                            x = int(a)
                            diff = np.unique(dom[q[dom] != q[x]] ^ x)
                            # Enumerate by cardinality, accepting only if no prior subset was accepted.
                            valid = ((I[:, None] & diff) != 0).all(1)
                            for candidates, target in [(I[valid], s), (diff, c)]:
                                keep: list[int] = []
                                for z in candidates:
                                    if all(z & i != i for i in keep):
                                        keep.append(int(z))
                                assert keep == target
                            n += 1
            for r in p[p.seed == seed]:
                h, q = hs[r.layer], qs[r.layer]
                x, z = h[r.a], h[r.a ^ 32]
                dest = (x & ~r.mask) | ((0 if r.mode == "ablate" else z) & r.mask)
                assert (
                    dest == r.state
                    and r.flip == (q[dest] != q[x])
                    and r.discord == (q[x] != q[z])
                )
                assert h[r.witness] == dest if r.witness >= 0 else dest not in h
                assert r.same == (dest in [x, z])
    if "--record" in sys.argv:
        with manifest.open("x") as f:
            f.write(digest)
    assert manifest.read_text() == digest
    print(n, len(files))


if __name__ == "__main__":
    main()
