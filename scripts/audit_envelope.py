import json
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case

from reasonforge.integration.audit import exhaust, validate
from reasonforge.integration.envelope import robust_reason
from reasonforge.memory import atomic
from reasonforge.probability import circuits as pc


def main() -> None:
    torch.set_num_threads(1)
    rows = []
    for seed in (11, 23, 37, 53, 71):
        c = load_case(seed)
        d = c.d
        r = c.target
        n = len(d.y)
        x = np.arange(n)
        tr = c.train
        counts = np.bincount(tr + n * d.y[tr], minlength=2 * n)
        p = pc.learn_psdd(pc.compile_sdd(np.ones(2 * n, int)), counts, 1)
        validate(p)
        e = {i: int(d.X[r.sample, i]) for i in r.fixed}
        pr = pc.compute_marginals(p, e)[-1]
        value = pr if r.label else 1 - pr
        event = r.mask(d)
        raw = (counts + 1).reshape(2, n)[:, event]
        assert Q(int(raw[r.label].sum()), int(raw.sum())) == value
        source = json.loads(Path(f"artifacts/env_v5/{seed}/done.json").read_text())
        details = []
        for v in (Q(1, 10), Q(1, 2), Q(9, 10)):
            # Move root P(X0=1) while retaining both conditional suffix distributions.
            prior = pc.reason_coverage(p, {0: 1})
            q = pc.repair_psdd(
                p, [v / prior if j & 1 else (1 - v) / (1 - prior) for j in range(n * 2)]
            )
            assert pc.reason_coverage(q, {0: 1}) == v
            m = pc.compute_marginals(q, e)[-1]
            details.append(str(m if r.label else 1 - m))
        A = d.codes == 7 * d.y
        B = d.codes == 7 * (1 - d.y)
        w = np.stack(
            (np.ones(n, int), 1 + 20 * A, 1 + 20 * B, A.astype(int), B.astype(int))
        )
        j = int(c.anchors[0])
        fixed = source["robust"]["fixed"]
        matched = ((x ^ j) & sum(1 << i for i in fixed)) == 0
        for row in w:
            total = int(row[matched].sum())
            for target in (c.old, d.y):
                assert int(row[matched & (target == d.y[j])].sum()) * 20 >= total * 19
        single = robust_reason(w[1:2], c.old, d.y, j)
        rows.append(
            {
                "seed": seed,
                "learned": str(value),
                "sensitivity": details,
                "single": single,
                "robust": source["robust"],
                "anchor": j,
            }
        )
    atomic(
        Path("results/integration/audit.json"),
        {
            "rows": rows,
            "small": [exhaust(n, s) for n in range(1, 6) for s in (11, 23, 37, 53, 71)],
        },
    )


if __name__ == "__main__":
    main()
