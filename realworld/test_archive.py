import csv
import json

import numpy as np
import torch

from realworld.base import PAIRS, SEEDS
from realworld.data import O, R
from realworld.evaluate import boot
from realworld.feedback import LUT, SELECT, code


def test_masks():
    assert code(torch.tensor([[2, 2, 2, 2], [2, 2, 2, 1]])).tolist() == [15, 7]
    assert LUT[15, 3, 0] == 0 and LUT[7, 3, 0] == 0.75**2
    assert LUT[7, 2].tolist() == [0, 0, 0, 1]
    assert LUT[7, 1].tolist() == [2, 1, 1, 0]


def test_minimum():
    x = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], float)
    r = boot([x, x], np.array([0, 0, 1, 1]))
    assert r["delta"] == r["lo"] == r["hi"] == 0 and r["p"] == 1


def test_choice():
    count = 0
    for t, a in PAIRS:
        for seed in SEEDS:
            b = torch.load(R / f"{t}-{a}/branches-{seed}.pt", weights_only=True)
            for k, (h, trace) in b.items():
                regime, method = k.split("-")
                if regime == "B":
                    assert method not in ["balanced", "dro"] and a == "resnet"
                if method not in SELECT:
                    continue
                for z in trace:
                    from realworld.feedback import MENU

                    assert (
                        MENU[np.array(z["scores"])[:, SELECT.index(method)].argmax()]
                        == z["choice"]
                    )
                    count += 1
    assert count == 12 * 12 * 4 * 5


def test_outputs():
    with (O / "statistics.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    for r in rows:
        assert int(r["wins"]) + int(r["ties"]) + int(r["losses"]) == 12
        assert 0 <= float(r["p"]) <= float(r["holm"]) <= 1
    with (O / "formal_certificates.jsonl").open() as f:
        assert sum(json.loads(line)["status"] == "EXHAUSTIVE" for line in f) == 55296
