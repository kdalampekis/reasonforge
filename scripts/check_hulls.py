"""Independent checker. Uses only Python integers and rationals after loading the parent."""

import json
from fractions import Fraction
from pathlib import Path

import torch

from reasonforge.core import digest


def check(case: dict, record: dict) -> None:
    seed = case["seed"]
    path = Path(f"artifacts/pilot_v1/D0_planted_{seed}/I0.pt")
    assert record["seed"] == seed and digest(path.read_bytes()) == record["parent"]
    state = {
        key: (value.double() * 256).round().long().tolist()
        for key, value in torch.load(path, weights_only=True).items()
    }

    def hidden(j):
        a = [(j >> k) & 1 for k in range(12)]
        for layer, scale in [(0, 1), (2, 256)]:
            a = [
                max(0, sum(x * w for x, w in zip(a, row, strict=True)) + scale * b)
                for row, b in zip(
                    state[f"{layer}.weight"], state[f"{layer}.bias"], strict=True
                )
            ]
        return a

    known = {}
    for j in case["balanced"]["required"]:
        s = j % 256
        known[s] = int(s & 3 == 3 or s & 12 == 12)
    assert record["status"] == "INFEASIBLE" and record["events"]
    for k, e in enumerate(record["events"]):
        test = known.copy()
        if "group" in e:
            assert (
                e["group"] not in known
                and e["excluded"] in (0, 1)
                and k + 1 < len(record["events"])
            )
            test[e["group"]] = e["excluded"]
            known[e["group"]] = 1 - e["excluded"]
        else:
            assert k + 1 == len(record["events"])
        p = e["proof"]
        terms: list[list[tuple[Fraction, list[int]]]] = [[], []]
        for j, q in zip(p["rows"], p["weights"], strict=True):
            assert 0 <= j < 4096 and Fraction(q) > 0
            terms[test[j % 256]].append((Fraction(q), hidden(j)))

        def center(part):
            assert part
            return [
                sum(w * a[i] for w, a in part) / sum(w for w, _ in part)
                for i in range(8)
            ]

        assert center(terms[0]) == center(terms[1])


if __name__ == "__main__":
    for c, r in zip(
        *[
            json.loads(Path(f"results/{p}.json").read_text())
            for p in ("next/balanced", "regions/hull")
        ],
        strict=True,
    ):
        check(c, r)
        print(c["seed"], "replayed")
