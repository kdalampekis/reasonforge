import json
import time
from pathlib import Path

import torch
from geometry_study import load_case

from reasonforge.core import digest
from reasonforge.memory import atomic
from reasonforge.regions.feasibility import options, propagate, replay, validate_hull
from reasonforge.solver import exact
from reasonforge.training import quantize


def main() -> None:
    torch.set_num_threads(1)
    results = []
    for case, dual in zip(
        *[
            json.loads(Path(f"results/next/{f}.json").read_text())
            for f in ("balanced", "dual")
        ],
        strict=True,
    ):
        seed = case["seed"]
        assert seed == dual["seed"]
        tick = time.perf_counter()
        c = load_case(seed)
        h = exact(c.d.X, quantize(c.parent)[:-1]).clip(min=0)
        req = {
            int(j): int(c.d.y[i])
            for i in case["balanced"]["required"]
            for j in c.g[c.d.source[i]]
        }
        if "A" in dual:
            proof = {"rows": dual["rows"], "weights": dual["multipliers"]}
            assert validate_hull(h, req, proof)
            events = [{"proof": proof}]
        else:
            events = propagate(h, req, c.g)
        status = replay(h, req, c.g, events)
        results.append(
            {
                "seed": seed,
                "parent": digest(
                    Path(f"artifacts/pilot_v1/D0_planted_{seed}/I0.pt").read_bytes()
                ),
                "events": events,
                "status": status,
                "options": options(status),
                "seconds": time.perf_counter() - tick,
            }
        )
        print(seed, status, len(events), flush=True)
    atomic(Path("results/regions/hull.json"), results)


if __name__ == "__main__":
    main()
