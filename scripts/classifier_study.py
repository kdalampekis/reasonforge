import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case
from transfer import admissions

from reasonforge.core import Table, digest
from reasonforge.explain import greedy
from reasonforge.integration.inference import (
    categorical_joint,
    evaluate,
    marginalize,
    posterior,
)
from reasonforge.memory import atomic, lock
from reasonforge.probability import circuits as pc
from reasonforge.probability.learning import PairCircuit
from reasonforge.solver import exact
from reasonforge.training import network, quantize


def trial(task, seed, out):
    if task == "D0":
        c = load_case(seed)
        d, net, train = c.d, c.parent, c.train
    else:
        d = admissions()
        src = Path(f"artifacts/transfer_v3/admissions_{seed}")
        net = network(10, seed)
        net.load_state_dict(torch.load(src / "parent.pt", weights_only=True))
        train = np.load(src / "train.npy")
    repair = np.random.default_rng(seed).choice(
        np.flatnonzero(d.split == "repair"), 32, replace=False
    )
    assert (d.split[train] == "train").all()
    x, y = d.X, d.y
    n = len(x)
    seen = list(range(0, x.shape[1], 2))
    dev = d.split == "dev"
    rows = []
    saved = {}
    for method in (
        "neural",
        "naive",
        "pairs",
        "psdd",
        "circuit",
        "features",
        "external",
        "param",
        "structure",
        "psdd_repair",
    ):
        start = time.perf_counter()
        ids = (
            np.r_[train, np.tile(repair, 8)]
            if method in ("param", "structure", "psdd_repair")
            else train
        )
        nodes = None
        if method == "neural":
            joint = net(torch.Tensor(x)).double().softmax(1).detach().numpy() / n
        elif method == "circuit":
            ac = PairCircuit(x.shape[1])
            file = Path(f"artifacts/probability_v1/{seed}/{task}_circuit_base.pt")
            ac.load_state_dict(torch.load(file, weights_only=True))
            joint = ac(torch.tensor(x)).double().exp().detach().numpy()
        elif method in ("psdd", "psdd_repair"):
            counts = np.bincount(ids + n * y[ids], minlength=2 * n)
            sdd = pc.compile_sdd(np.ones(2 * n, int))
            psdd = pc.learn_psdd(sdd, counts, 1)
            nodes = len(psdd.nodes)
            joint = np.array(list(map(float, psdd.mass))).reshape(2, n).T
            for i in np.flatnonzero(dev)[:4]:
                e = {k: int(x[i, k]) for k in seen}
                prob = pc.compute_marginals(psdd, e)[-1]
                match = (x[:, seen] == x[i, seen]).all(1)
                raw = (counts + 1).reshape(2, n)[:, match]
                assert prob == Fraction(int(raw[1].sum()), int(raw.sum()))
        elif method == "features":
            h = exact(x, quantize(net)[:2]).clip(min=0)
            phi = (h > np.median(h[train], axis=0)).astype(int)
            q = categorical_joint(phi, y, ids)
            joint = q / q.sum(1, keepdims=True) / n
        elif method == "external":
            # Neural posterior with a learned unlabeled input prior for completion.
            prior = categorical_joint(x, y, ids).sum(1)
            joint = (
                net(torch.Tensor(x)).double().softmax(1).detach().numpy()
                * prior[:, None]
            )
        else:
            joint = categorical_joint(
                x, y, ids, 2 if method in ("pairs", "structure") else 1
            )
        build = time.perf_counter() - start
        assert np.isclose(joint.sum(), 1, atol=1e-5) and np.all(joint > 0), (
            method,
            joint.sum(),
            joint.min(),
        )
        start = time.perf_counter()
        p = posterior(joint)
        missing = marginalize(x, joint, seen)
        elapsed = time.perf_counter() - start
        pred = (p > 0.5).astype(int)
        t = Table(x, pred)
        sample = int(repair[0])
        fixed = greedy(t, sample)
        region = (x[:, fixed] == x[sample, list(fixed)]).all(1)
        assert np.all(pred[region] == pred[sample])
        saved[method] = joint
        rows.append(
            dict(
                method=method,
                **evaluate(p[dev], y[dev]),
                missing=evaluate(missing[dev], y[dev]),
                fixed=fixed,
                size=len(fixed),
                sample=sample,
                seconds=build,
                query=elapsed,
                nodes=nodes,
            )
        )
    np.savez_compressed(out / "joint.npz", **saved)
    atomic(
        out / "done.json",
        {
            "task": task,
            "seed": seed,
            "rows": rows,
            "repair": repair.tolist(),
            "sha": digest((out / "joint.npz").read_bytes()),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path("artifacts/classifier_v5")
    with lock(root):
        for task in ("D0", "D4"):
            for seed in (11, 23, 37, 53, 71):
                out = root / f"{task}_{seed}"
                if (out / "done.json").exists():
                    continue
                out.mkdir(exist_ok=True)
                trial(task, seed, out)
                print(task, seed, flush=True)
