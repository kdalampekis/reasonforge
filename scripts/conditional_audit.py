import json
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from value_study import deep, priors
from vision_train import SEEDS

from reasonforge.core import bits
from reasonforge.memory import atomic
from reasonforge.probability import circuits as pc
from reasonforge.solver import exact
from reasonforge.training import quantize


def query(seed):
    raw = bits(14)
    y = raw[:, 0] * raw[:, 1] | raw[:, 2] * raw[:, 3]
    root = Path(f"artifacts/value_v6/{seed}")
    record = json.loads((root / "done.json").read_text())
    j = next(
        r["source"]
        for r in record["archived"]["rows"]
        if r["formal"]["flip"] and not r["formal"]["source_changes"]
    )
    a = np.load(f"artifacts/acquire_v4/majority_{seed}/inputs.npz")
    net = deep(seed)
    net.load_state_dict(torch.load(root / "parent.pt", weights_only=True))
    pred = exact(raw[:, a["perm"]], quantize(net)).argmax(1)
    assert pred[j] == y[j]
    code = (
        raw[:, 7] * 4
        + 2 * ((raw[:, 11:].sum(1) >= 2) != y)
        + ((raw[:, 8:11].sum(1) >= 2) != y)
    )
    assert np.all(np.bincount(code) == 2048)
    prob = priors()[0][code]
    weights = np.stack([prob, np.ones(len(y), int), 1 + 20 * (code % 4 == 3)])
    p = pc.learn_psdd(pc.compile_sdd(np.ones(len(y), int)), prob)
    reason = pc.probabilistic_reason(p, pred, j, Fraction(19, 20))
    idx = np.arange(len(y))

    def audit(cols):
        mask = sum(1 << i for i in cols)
        select = ((idx ^ j) & mask) == 0
        total = weights[:, select].sum(1)
        decision = weights[:, select & (pred == pred[j])].sum(1)
        truth = weights[:, select & (y == y[j])].sum(1)
        return total, decision, truth

    def record_reason(cols):
        t, d, v = audit(cols)
        return {
            "fixed": list(cols),
            "mass": t.tolist(),
            "decision": d.tolist(),
            "true": v.tolist(),
        }

    single = record_reason(reason["fixed"])
    assert Fraction(single["decision"][0], single["mass"][0]) == Fraction(
        reason["probability"]
    )
    event = {i: int(raw[j, i]) for i in reason["fixed"]}
    assert pc.reason_coverage(p, event) == Fraction(single["mass"][0], int(prob.sum()))
    tested = 0
    for k in range(15):
        for cols in combinations(range(14), k):
            t, d, v = audit(cols)
            tested += 1
            if k < len(reason["fixed"]):
                assert 20 * d[0] < 19 * t[0]
            if np.all(20 * np.minimum(d, v) >= 19 * t):
                return {
                    "seed": seed,
                    "source": j,
                    "tested": tested,
                    "single": single,
                    "robust": record_reason(cols),
                }
    raise AssertionError


if __name__ == "__main__":
    torch.set_num_threads(1)
    atomic(Path("results/iteration/conditional.json"), [query(s) for s in SEEDS])
