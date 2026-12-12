import json
from itertools import product
from pathlib import Path

import numpy as np
from geometry_study import load_case

from reasonforge.discovery.representation import separator
from reasonforge.memory import atomic
from reasonforge.regions.feasibility import replay
from reasonforge.solver import exact
from reasonforge.training import quantize


def main() -> None:
    c = load_case(11)
    rows = json.loads(Path("artifacts/diagnosis_v4/11/done.json").read_text())["rows"]
    req = {i: int(c.d.y[i]) for i in rows}
    chain = json.loads(Path("results/discovery/expansion.json").read_text())[0][
        "extensions"
    ][1]["chain"]
    X = c.d.X
    h = np.column_stack(
        (exact(X, quantize(c.parent)[:2]).clip(min=0), X[:, 2] * X[:, 3])
    )
    assert replay(h, req, c.g, chain) == "UNKNOWN"
    for e in chain:
        req.update(dict.fromkeys(c.g[e["group"]].tolist(), 1 - e["excluded"]))
    free = [i for i, g in enumerate(c.g) if g[0] not in req]
    assert free == [3, 12]
    results = []
    for bits in product((0, 1), repeat=len(free)):
        labels = req.copy()
        for i, b in zip(free, bits):
            labels.update(dict.fromkeys(c.g[i].tolist(), b))
        ans = separator(h, np.array([labels[j] for j in range(len(X))]))
        results.append(dict(bits=bits, **ans))
        print(bits, ans["status"])
    atomic(Path("results/discovery/branches.json"), results)


if __name__ == "__main__":
    main()
