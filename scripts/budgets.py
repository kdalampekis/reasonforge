import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from reasonforge.core import digest
from reasonforge.data import world
from reasonforge.experiment import metrics
from reasonforge.memory import atomic, lock
from reasonforge.p3.domain import dependence, groups, mutable, order_budget, paired
from reasonforge.p3.learn import Update
from reasonforge.solver import exact
from reasonforge.training import checkpoint, network, quantize


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    d = world("D1")
    X, Y = torch.Tensor(d.X), torch.tensor(d.y)
    root = Path("artifacts/budget_v1")
    with lock(root):
        for seed in (11, 23, 37, 53, 71):
            base = Path("artifacts/f2_v1") / str(seed)
            inp = json.loads((base / "results.json").read_text())
            sha = inp["arms"][0]["hash"]
            assert digest((base / "I0.pt").read_bytes()) == sha
            idx = np.load(base / "splits.npz")
            sets = {k: idx[k] for k in ("iid", "independent", "reverse")}
            parent = network(64, seed)
            parent.load_state_dict(torch.load(base / "I0.pt", weights_only=True))
            old = exact(d.X, quantize(parent)).argmax(1)
            pairs = paired(d, old)
            assert len(np.unique(pairs[:, 1])) == len(pairs)
            for cap in (1, 5, 20, 100, 500):
                for spread in (0, 1):
                    key = f"{seed}_{cap}_{spread}"
                    path = root / f"{key}.json"
                    if path.exists():
                        continue
                    ids = order_budget(pairs[:, 1], d.source, cap, bool(spread), seed)
                    assert len(ids) == cap and np.all(d.split[ids] == "repair")
                    tick = time.perf_counter()
                    net = copy.deepcopy(parent)
                    trainer = Update(net, X, Y, idx["train"], groups(d), seed)
                    trainer.fit(
                        "multi", ids, pairs, tuple(inp["S"]), 60, d.codes == 7 * d.y
                    )
                    checkpoint(net, path.with_suffix(".pt"))
                    p = exact(d.X, quantize(net)).argmax(1)
                    result = {
                        "seed": seed,
                        "cap": cap,
                        "spread": spread,
                        "n_source": len(np.unique(d.source[ids])),
                        "positive": int(d.y[ids].sum()),
                        "ids": ids.tolist(),
                        "seconds": time.perf_counter() - tick,
                        "curve": trainer.curve,
                        "metrics": metrics(d, p, sets, old),
                        "parent": sha,
                        "model": digest(path.with_suffix(".pt").read_bytes()),
                        "corrected": int((p[ids] == d.y[ids]).sum()),
                        "dependence": dependence(d, p, mutable(d)),
                    }
                    atomic(path, result)
                    print(
                        key,
                        result["n_source"],
                        result["positive"],
                        result["metrics"]["independent"],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
