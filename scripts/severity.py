import time
from pathlib import Path

import iteration_audit
import numpy as np
import torch
from iteration_audit import read, save
from mechanism import ARCHS, ROOT, SEEDS, branch, inputs
from mechanism_audit import OUT, evaluate
from value_study import deep

from reasonforge.core import digest
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize

BASE = Path("artifacts/severity_v8")


def run(seed, arch, out):
    tick = time.monotonic()
    x, y, codes, split, tr, _ = inputs(seed)
    X, Y = torch.Tensor(x), torch.tensor(y)
    parent = ROOT / str(seed) / arch / "parent.pt"
    net = network(14, seed) if arch == "original" else deep(seed)
    p = evaluate(net, x, parent)
    layers = quantize(net)
    z = exact(x, layers) / 256 ** len(layers)
    count = (codes != y[:, None]).sum(1)
    shift = (split == "dev") & (count == 2)
    rows = []
    for j, u, v, _, _ in read(parent.parents[1] / "done.json")[arch]["pairs"]:
        row = {"arch": arch, "seed": seed, "anchor": j, "label": int(y[j])}
        for name, q in [("minimal", u), ("other", v)]:
            assert p[q] != y[q] and split[q] == "repair"
            child, _ = branch(net, X, Y, tr, p, [q], seed, "mean")
            f = out / f"{j}_{name}.pt"
            checkpoint(child, f)
            pred = exact(x, quantize(child)).argmax(1)
            assert np.array_equal(pred, evaluate(child, x, f))
            row.update(
                {
                    name + "_id": q,
                    name + "_reversed": int(count[q]),
                    name + "_severity": float(z[q, 1 - y[q]] - z[q, y[q]]),
                    name + "_shift": float((pred[shift] == y[shift]).mean()),
                    name + "_fixed": int(pred[q] == y[q]),
                    name + "_sha": digest(f.read_bytes()),
                }
            )
        rows.append(row)
    atomic(out / "done.json", {"rows": rows, "seconds": time.monotonic() - tick})


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = []
    with lock(BASE):
        for seed in SEEDS:
            for arch in ARCHS:
                out = BASE / f"{arch}_{seed}"
                out.mkdir(exist_ok=True)
                if not (out / "done.json").exists():
                    run(seed, arch, out)
                results.extend(read(out / "done.json")["rows"])
            print(seed, flush=True)
    iteration_audit.OUT = OUT
    save("severity", results)
    atomic(
        OUT / "severity_hashes.json",
        {
            str(f): digest(f.read_bytes())
            for f in BASE.rglob("*")
            if f.suffix in (".pt", ".json")
        },
    )
