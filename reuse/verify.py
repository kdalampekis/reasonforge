import hashlib
import json
import sys

import numpy as np
import torch
from torch import nn

from reuse.core import OUT, ROOT, Net, T, codes, data, forward, risk
from reuse.results import read


def main():
    paths = sorted([*ROOT.glob("*/*/*/*"), *OUT.glob("*.csv")])
    digest = "".join(
        hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p) + "\n" for p in paths
    )
    f = OUT / "manifest.sha256"
    if "--record" not in sys.argv:
        assert digest == f.read_text()
    for study in [8, 9]:
        a = read("study" + str(study))
        assert len(a) == 32 * (10 if study == 8 else 9)
        for r in a:
            seed, y, tr, v = data(study, r.law, int(r.seed % 100))
            assert seed == r.seed
            d = ROOT / str(study) / str(seed) / r.mode
            t = json.loads((d / "trace.json").read_text())
            assert len(t) == 60 and sum(i[2] for i in t) == (
                0 if r.mode == "ordinary" else 60 if study == 8 else 10
            )
            m = Net()
            m.load_state_dict(torch.load(d / "20.pt", weights_only=True))
            if r.params > 91:
                j = int(r.layer)
                base = torch.load(d.parent / "aug" / "20.pt", weights_only=True)
                assert all(torch.equal(base[k], z) for k, z in m.state_dict().items())
                m.layers[j] = nn.Linear(6, 7, dtype=torch.double)
                m.layers[j + 1] = nn.Linear(7, 6 if j == 0 else 1, dtype=torch.double)
                assert len(set(a.params[(a.seed == seed) & (a.params > 91)])) == 1
            m.load_state_dict(torch.load(d / "60.pt", weights_only=True))
            with torch.no_grad():
                h, _, logits = forward(m, T)
                p = (logits.numpy() > 0).astype(int)
                assert np.array_equal(m(T).numpy() > 0, p)
                assert all(r[k] == z for k, z in risk(codes(h), p, y, v).items())
                assert r.train == (p[tr] == y[tr]).mean()
    a = read("organization8")
    assert len(a) == 224 and (a.raw == a.reverse).all()
    assert len(read("probe8")) == 5376 and len(read("sequential8")) == 448
    if "--record" in sys.argv:
        with f.open("x") as out:
            out.write(digest)
    print(len(paths), "files verified")


if __name__ == "__main__":
    main()
