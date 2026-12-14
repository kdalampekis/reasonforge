import sys
import time

import numpy as np
import torch

from reuse.core import ROOT, T, codes, data, forward, historical, risk, save, train

FIXED = ["ordinary", "aug", "sep", "class", "first", "complete", "shuffled"]


def run(study):
    folder = ROOT / str(study)
    folder.mkdir(parents=True)
    rows = []
    modes = (
        FIXED + ["guided", "fresh", "random"]
        if study % 20 == 8
        else ["ordinary"]
        + [
            a + "_" + b
            for a in ["early", "middle", "late", "periodic"]
            for b in ["aug", "complete"]
        ]
    )
    for law in range(1, 5):
        for k in range(8):
            seed, y, tr, v = data(study, law, k)
            for slot, mode in enumerate(
                np.random.default_rng(seed + 900).permutation(modes).tolist()
            ):
                path = folder / str(seed) / mode
                path.mkdir(parents=True)
                start = time.perf_counter()
                m, j, unit = train(seed, y, tr, mode, path)
                elapsed = time.perf_counter() - start
                with torch.no_grad():
                    h, _, z = forward(m, T)
                    p = (z.numpy() > 0).astype(int)
                rows.append(
                    dict(
                        seed=seed,
                        law=law,
                        mode=mode,
                        slot=slot,
                        layer=j,
                        unit=unit,
                        params=sum(a.numel() for a in m.parameters()),
                        seconds=elapsed,
                        train=(p[tr] == y[tr]).mean(),
                        flips=(p[v] != p[v ^ 32]).mean(),
                        **risk(codes(h), p, y, v),
                    )
                )
        print(study, law, flush=True)
    save("study" + str(study), rows)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "audit":
            historical()
        else:
            run(int(arg))
