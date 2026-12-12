import copy
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case
from torch.nn import functional as F

from reasonforge.core import digest
from reasonforge.discovery.interactions import differences, sensitivity, shapley
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, quantize


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/gates_v4")
    with lock(root):
        for seed in (11, 23, 37, 53, 71):
            out = root / str(seed)
            if (out / "done.json").exists():
                continue
            out.mkdir(exist_ok=True)
            tick = time.perf_counter()
            c = load_case(seed)
            ids = c.pools["multi"]
            weights = quantize(c.parent)

            def metrics(p, c=c, ids=ids):
                return [
                    int(((c.old != c.d.y) & (p == c.d.y)).sum()),
                    int(((c.old == c.d.y) & (p != c.d.y)).sum()),
                    int((np.ptp(p[c.g], axis=1) != 0).sum()),
                    int(not c.target.holds(c.d, p)),
                    sum(r.holds(c.d, p) for r in c.rules),
                    int((p[ids] != c.old[ids]).sum()),
                    int((p[c.anchors] != c.old[c.anchors]).sum()),
                ]

            preds = []
            for mask in range(256):
                w = copy.deepcopy(weights)
                for i in range(8):
                    if mask >> i & 1:
                        w[1 + i // 4][0][:, i % 4] = 0
                preds.append(exact(c.d.X, w).argmax(1))
            assert np.array_equal(preds[0], c.old)
            table = np.array([metrics(p) for p in preds])
            pairs = list(combinations(range(8), 2))
            pair = [
                {
                    "units": list(u),
                    "interaction": differences(table, u).tolist(),
                    "shapley": shapley(table, *u).tolist(),
                }
                for u in pairs
            ]
            triples = [
                {"units": list(u), "interaction": differences(table, u).tolist()}
                for u in combinations(range(8), 3)
            ]

            def rank(units, table=table):
                m = table[sum(1 << i for i in units)]
                return m[5] - m[6], m[4]

            chosen = max(pairs, key=rank)
            rng = np.random.default_rng(seed)
            random = pairs[int(rng.integers(len(pairs)))]
            # Restore one donor activation for each same-source repair error with a correct variant.
            donor = []
            target = []
            for j in ids:
                group = c.g[c.d.source[j]]
                good = group[c.old[group] == c.d.y[j]]
                if len(good):
                    target.append(int(j))
                    donor.append(int(good[0]))
            patch = []
            a = exact(c.d.X, weights[:1]).clip(min=0)
            b = exact(c.d.X, weights[:2]).clip(min=0)
            for i in range(8):
                h = (a if i < 4 else b)[target].copy()
                h[:, i % 4] = (a if i < 4 else b)[donor, i % 4]
                if i < 4:
                    h = (h @ weights[1][0].T + 256 * weights[1][1]).clip(min=0)
                z = h @ weights[2][0].T + 65536 * weights[2][1]
                patch.append(int((z.argmax(1) == c.d.y[target]).sum()))
            models = []
            for name, units in (("selected", chosen), ("random", random), ("full", ())):
                net = copy.deepcopy(c.parent)
                opt = torch.optim.Adam(net.parameters(), lr=0.0003)
                rng = np.random.default_rng(seed + 123)
                trace = []
                for _ in range(60):
                    batch = np.r_[rng.choice(c.train, 96), rng.choice(ids, 32)]
                    loss = F.cross_entropy(net(c.X[batch]), c.Y[batch]) + F.mse_loss(
                        net(c.X[c.anchors]), c.teacher[c.anchors]
                    )
                    opt.zero_grad()
                    loss.backward()
                    if units:
                        for k, m in enumerate((net[0], net[2], net[4])):
                            m.bias.grad.zero_()
                            keep = torch.zeros_like(m.weight)
                            for i in units:
                                if k == 1 + i // 4:
                                    keep[:, i % 4] = 1
                            m.weight.grad.mul_(keep)
                    opt.step()
                    trace.append(loss.item())
                path = out / f"{name}.pt"
                checkpoint(net, path)
                p = exact(c.d.X, quantize(net)).argmax(1)
                preds.append(p)
                models.append(
                    {
                        "method": name,
                        "units": units,
                        "metrics": metrics(p),
                        "sha": digest(path.read_bytes()),
                        "curve": trace,
                    }
                )
            np.savez_compressed(
                out / "decisions.npz", pred=np.stack(preds), table=table
            )
            atomic(
                out / "done.json",
                {
                    "seed": seed,
                    "pairs": pair,
                    "triples": triples,
                    "seconds": time.perf_counter() - tick,
                    "repair": sensitivity(c.parent, c.X[ids], c.Y[ids]),
                    "anchor": sensitivity(c.parent, c.X[c.anchors], c.Y[c.anchors]),
                    "target": target,
                    "donor": donor,
                    "patch": patch,
                    "models": models,
                },
            )
            print(seed, chosen, patch, [r["metrics"] for r in models], flush=True)


if __name__ == "__main__":
    main()
