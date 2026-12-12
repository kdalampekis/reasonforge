import copy
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case

from reasonforge.core import digest
from reasonforge.memory import atomic
from reasonforge.p3.changes import partition
from reasonforge.solver import exact
from reasonforge.training import quantize


def main() -> None:
    torch.set_num_threads(1)
    results = []
    for seed in (11, 23, 37, 53, 71):
        tick = time.perf_counter()
        c = load_case(seed)
        w = quantize(c.parent)
        a = c.anchors
        ids = c.pools["multi"]
        pred = {}
        rows: list[dict] = []
        for i, j in [
            *[(i, -1) for i in range(16)],
            *[(-1, j) for j in range(8)],
            *product(range(16), range(8)),
        ]:
            layers = copy.deepcopy(w)
            if i >= 0:
                layers[1][0][:, i] = 0
            if j >= 0:
                layers[2][0][:, j] = 0
            p = exact(c.d.X, layers).argmax(1)
            pred[i, j] = p
            changes = p != c.old
            joint = (
                changes & (pred[i, -1] == c.old) & (pred[-1, j] == c.old)
                if min(i, j) >= 0
                else np.zeros_like(changes)
            )
            rows.append(
                {
                    "i": i,
                    "j": j,
                    "corrected": int(changes[ids].sum()),
                    "lost": int(changes[a].sum()),
                    "joint_only": int(joint.sum()),
                    "joint_corrections": int(joint[ids].sum()),
                    "partition": np.bincount(
                        partition(c.old, p, c.d.y), minlength=4
                    ).tolist(),
                }
            )
        path = Path("artifacts/boolean_v3") / str(seed) / "pairs.npz"
        np.savez_compressed(
            path, pred=np.stack(list(pred.values())), indices=np.array(list(pred))
        )
        results.append(
            {
                "seed": seed,
                "seconds": time.perf_counter() - tick,
                "sha": digest(path.read_bytes()),
                "rows": rows,
            }
        )
        print(
            seed,
            [
                (
                    len(part),
                    sum(bool(r["corrected"] and r["lost"]) for r in part),
                    sum(r["joint_only"] > 0 for r in part),
                    sum(r["joint_corrections"] > 0 for r in part),
                )
                for part in (rows[:24], rows[24:])
            ],
        )
    atomic(Path("results/regions/ablation.json"), results)


if __name__ == "__main__":
    main()
