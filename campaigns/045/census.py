import json
import sys
import time
from pathlib import Path

import numpy as np
from common import MASKS, bits, pack
from full import lattice


def layers(w, wide):
    out = []
    k = 0
    prev = 16
    for dim in [96, 48, 24, 2] if wide else [32, 16, 2]:
        end = k + dim * prev
        out.append((w[k:end].reshape(dim, prev), w[end : end + dim]))
        prev = dim
        k = end + dim
    assert k == len(w)
    return out


def forward(x, net, wide):
    for w, b in net:
        x = w @ x + b
        if len(b) > 2:
            x = np.tanh(x) if wide else np.maximum(0, x)
    return x[1] - x[0]


def census(d):
    start = time.process_time()
    margins = []
    with pack(d, "opaque") as z, (d / "policies.jsonl").open("x") as out:
        for j in range(8):
            net = layers(z[f"w{j}"], j % 2)
            for x in z[f"x{j}"]:
                q = np.array(
                    [forward(row, net, j % 2) for row in bits(MASKS ^ x).astype(float)]
                )
                margins.append(q)
                g, h = lattice(MASKS, q > 0, 16)
                print(json.dumps([h, [[sorted(v) for v in a] for a in g]]), file=out)
    np.save(d / "margins.npy", np.array(margins))
    print("census cpu", time.process_time() - start)


if __name__ == "__main__":
    census(Path(sys.argv[1]))
