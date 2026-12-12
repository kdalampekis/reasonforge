import time
from pathlib import Path

import numpy as np
import torch

from reasonforge.core import Table, digest, environment
from reasonforge.data import world
from reasonforge.experiment import discover, metrics
from reasonforge.explain import greedy, independence
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, fit, network, quantize


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = world("D1")
    a, b = d.mask, (5, 16, 61)
    root = Path("artifacts/f2_v1")
    X, Y = torch.Tensor(d.X), torch.tensor(d.y)
    with lock(root):
        for seed in (11, 23, 37, 53, 71):
            path = root / str(seed)
            if (path / "results.json").exists():
                continue
            path.mkdir()
            start = time.perf_counter()

            def aligned(part, n, offset, reverse=False, seed=seed):
                idx = d.draw(part, n, float(not reverse), seed + offset)
                return idx // 64 * 64 + 63 * (d.y[idx] ^ int(reverse))

            train = aligned("train", 8000, 0)
            pool = np.array(list(dict.fromkeys(aligned("repair", 1000, 1).tolist())))
            sets = {
                "iid": aligned("dev", 1000, 2),
                "independent": d.draw("dev", 2000, -1, seed + 3),
                "reverse": aligned("dev", 2000, 4, True),
            }
            np.savez(path / "splits.npz", train=train, repair=pool, **sets)
            net = network(64, seed)
            base = fit(net, X, Y, train, sets["iid"], seed, 30)
            old = exact(d.X, quantize(net)).argmax(1)
            table = Table(d.X, old)
            j, S, batch, records = discover(table, d, pool, 10, seed)
            data = {
                "seed": seed,
                "sample": j,
                "S": S,
                "class": int(old[j]),
                "records": records,
                "witnesses": len(batch["I3"]),
                "arms": [],
                "environment": environment(),
                "script": digest(Path(__file__).read_bytes()),
            }
            for arm in ["I0"] + (["I3"] if batch["I3"] else []):
                curve = (
                    base
                    if arm == "I0"
                    else fit(
                        net,
                        X,
                        Y,
                        train,
                        sets["iid"],
                        seed + 100,
                        5,
                        arm,
                        np.array(batch["I3"]),
                        S,
                    )
                )
                checkpoint(net, path / f"{arm}.pt")
                p = exact(d.X, quantize(net)).argmax(1)
                t = Table(d.X, p)
                reasons = [greedy(t, int(i)) for i in pool[:10]]
                overlap = [
                    int(bool(set(s) & set(a))) + 2 * int(bool(set(s) & set(b)))
                    for s in reasons
                ]
                target = t.check(d.X[j], S, int(old[j]))
                data["arms"].append(
                    {
                        "arm": arm,
                        "hash": digest((path / f"{arm}.pt").read_bytes()),
                        "curve": curve,
                        "reasons": reasons,
                        "overlap": [overlap.count(i) for i in range(4)],
                        "pairs": [independence(t, m) for m in (a, b)],
                        "target": target.model_dump(),
                        "metrics": metrics(d, p, sets, old),
                        "queries": [q.model_dump() for q in t.calls],
                    }
                )
            data["seconds"] = time.perf_counter() - start
            atomic(path / "results.json", data)
            print(
                seed,
                S,
                len(batch["I3"]),
                [
                    (
                        r["overlap"],
                        r["target"]["status"],
                        [x["status"] for x in r["pairs"]],
                        r["metrics"]["independent"],
                    )
                    for r in data["arms"]
                ],
                flush=True,
            )


if __name__ == "__main__":
    main()
