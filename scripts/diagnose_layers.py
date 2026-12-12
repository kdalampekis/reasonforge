import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case
from torch.nn import functional as F

from reasonforge.core import digest
from reasonforge.discovery.representation import expansions, margin, separator
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, quantize


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/diagnosis_v4")
    with lock(root):
        for item in json.loads(Path("results/next/balanced.json").read_text()):
            seed = item["seed"]
            c = load_case(seed)
            path = root / str(seed)
            if (path / "done.json").exists():
                continue
            path.mkdir(exist_ok=True)
            ids = item["balanced"]["required"]
            rows = np.unique(c.g[c.d.source[ids]])
            X = c.d.X
            y = c.d.y[rows]
            assert np.isin(c.d.split[rows], ["train", "repair"]).all()
            layers = quantize(c.parent)
            results = []
            tick = time.perf_counter()
            for k in (0, 1, 2):
                h = exact(X, layers[:k]).clip(min=0)
                f = h[rows]
                r = separator(f, y)
                acc = {}
                for den in (100, 10):
                    acc[str(den)] = margin(f, y, 256**k, den)
                nuis = separator(f, X[rows, 8])
                results.append(
                    {"layer": k, "semantic": r, "nuisance": nuis, "margin": acc}
                )
                print(
                    seed,
                    k,
                    r["status"],
                    [v["status"] for v in acc.values()],
                    flush=True,
                )
            lib = np.column_stack((X[:, 0] * X[:, 1], X[:, 2] * X[:, 3]))
            additions = expansions(f, y, lib[rows])
            for a in additions:
                if a["status"] == "FEASIBLE":
                    z = (
                        np.column_stack(
                            (h, lib[:, a["columns"]], np.ones(len(X), int))
                        ).astype(object)
                        @ a["weights"]
                    )
                    p = (z > 0).astype(int)
                    a.update(
                        inconsistent=int((np.ptp(p[c.g], axis=1) > 0).sum()),
                        correct=int((p == c.d.y).sum()),
                    )
            models = []
            for arm in ("head", "partial", "full", "staged", "representation"):
                net = copy.deepcopy(c.parent)
                opt = torch.optim.AdamW(net.parameters(), lr=0.003)
                curve = []
                for step in range(120):
                    opt.zero_grad()
                    z = net[:-1](c.X[rows])
                    loss = F.cross_entropy(net[-1](z), c.Y[rows])
                    if arm == "representation":
                        loss = (
                            loss
                            + 0.1
                            * net[:-1](c.X[c.g[c.d.source[ids]]])
                            .var(1, unbiased=False)
                            .mean()
                        )
                    loss.backward()
                    freeze = {
                        "head": 4,
                        "partial": 2,
                        "staged": 4 - 2 * (step // 40),
                    }.get(arm, 0)
                    for layer in net[:freeze]:
                        for param in layer.parameters():
                            param.grad = None
                    opt.step()
                    curve.append(loss.item())
                file = path / f"{arm}.pt"
                checkpoint(net, file)
                p = exact(X, quantize(net)).argmax(1)
                models.append(
                    {
                        "method": arm,
                        "sha": digest(file.read_bytes()),
                        "curve": curve,
                        "errors": int((p[rows] != y).sum()),
                        "inconsistent": int((np.ptp(p[c.g], axis=1) > 0).sum()),
                        "lost": int((p[c.anchors] != c.old[c.anchors]).sum()),
                        "dev": float(
                            (p[c.d.split == "dev"] == c.d.y[c.d.split == "dev"]).mean()
                        ),
                    }
                )
            atomic(
                path / "done.json",
                {
                    "seed": seed,
                    "rows": rows.tolist(),
                    "layers": results,
                    "additions": additions,
                    "models": models,
                    "seconds": time.perf_counter() - tick,
                },
            )


if __name__ == "__main__":
    main()
