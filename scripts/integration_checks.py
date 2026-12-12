"""Supplemental checks with direct counts, graph traversal and paired source resampling."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case
from images import scores

from reasonforge.core import digest
from reasonforge.memory import atomic
from reasonforge.regions.rgb import Manifest, load_rgb, rgb_model
from reasonforge.solver import exact
from reasonforge.training import network, quantize


def read(path):
    return json.loads(Path(path).read_text())


def conflict(features, sources, labels):
    adjacency = defaultdict(set)
    for row, source in zip(features, sources):
        key = row.tobytes()
        adjacency[key].add(int(source))
        adjacency[int(source)].add(key)
    seen = set()
    for start in labels:
        if start in seen:
            continue
        active = [start]
        while active:
            v = active.pop()
            if v in seen:
                continue
            if v in labels and labels[v] != labels[start]:
                return True
            seen.add(v)
            active.extend(adjacency[v] - seen)
    return False


def synthetic(seed):
    c = load_case(seed)
    d = c.d
    path = Path(f"artifacts/env_v5/{seed}")
    data = read(path / "done.json")
    a = d.codes == 7 * d.y
    b = d.codes == 7 * (1 - d.y)
    w = np.stack(
        [np.ones(len(a), int), 1 + 20 * a, 1 + 20 * b, a.astype(int), b.astype(int)]
    )
    valid = d.split == "dev"
    for row in data["rows"]:
        model = network(12, seed)
        file = path / f"{row['method']}.pt"
        assert digest(file.read_bytes()) == row["sha"]
        model.load_state_dict(torch.load(file, weights_only=True))
        p = exact(d.X, quantize(model)).argmax(1)
        assert np.allclose(
            row["accuracy"],
            [np.average(p[valid] == d.y[valid], weights=v[valid]) for v in w],
        )
    index = [11, 23, 37, 53, 71].index(seed)
    for layer, report in enumerate(data["layers"]):
        h = exact(d.X, quantize(c.parent)[:layer]).clip(min=0)
        for key in ("balanced", "full"):
            ids = (
                read("results/next/balanced.json")[index]["balanced"]["required"]
                if key == "balanced"
                else np.arange(256)
            )
            labels = {int(d.source[i]): int(d.y[i]) for i in ids}
            for trial in report[key]:
                bad = conflict(
                    np.column_stack((h, d.X[:, trial["subset"]])), d.source, labels
                )
                assert bad == (trial["status"] == "INFEASIBLE")
    ranking = []
    for r in read(f"artifacts/strategies_v1/D0_{seed}/inputs.json")["reasons"]:
        s = r["fixed"]
        mask = (d.X[:, s] == d.X[r["sample"], s]).all(1)
        assert (c.old[mask] == r["label"]).all()
        error = mask & (c.old != d.y)
        risk = [Q(int(v[error].sum()), int(v.sum())) for v in w]
        conditional = [
            Q(int(v[error].sum()), int(v[mask].sum())) if v[mask].sum() else None
            for v in w
        ]
        ranking.append(
            {
                "sample": r["sample"],
                "risk": list(map(str, risk)),
                "conditional": [str(q) if q is not None else None for q in conditional],
                "maxrisk": str(max(risk)),
            }
        )
    return {
        "seed": seed,
        "rows": ranking,
        "worst_first": sorted(
            range(len(ranking)), key=lambda i: Q(ranking[i]["maxrisk"]), reverse=True
        ),
    }


def paired():
    root = Path("data/waterbirds")
    x, y, (_, _, ids), g = load_rgb(
        root / "train.npz",
        Manifest.model_validate_json((root / "train.json").read_text()),
    )
    results = []
    for method in ("frequency", "class", "oracle"):
        rows = []
        for seed in (11, 23, 37, 53, 71):
            net = rgb_model(2)
            net.load_state_dict(
                torch.load(
                    f"artifacts/balance_v5/waterbirds_{seed}/{method}.pt",
                    weights_only=True,
                )
            )
            rows.append((scores(net, x[ids]).argmax(1) == y[ids]).numpy())
        results.append(np.stack(rows))
    values = np.stack(results)
    rng = np.random.default_rng(53)
    groups = []
    original = []
    for i in range(4):
        part = values[:, :, (2 * y[ids].numpy() + g[ids]) == i]
        index = rng.integers(part.shape[-1], size=(5000, part.shape[-1]))
        original.append(part.mean((1, 2)))
        groups.append(part.mean(1)[:, index].mean(2))
    worst = np.min(groups, axis=0)
    return {
        "source_bootstrap": np.quantile(worst[2] - worst[0], [0.025, 0.975]).tolist(),
        "metric": "minimum of seed-averaged group accuracies",
        "point": float(np.min(original, axis=0)[2] - np.min(original, axis=0)[0]),
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    atomic(
        Path("results/integration/checks.json"),
        {
            "priorities": [synthetic(s) for s in (11, 23, 37, 53, 71)],
            "waterbirds": paired(),
        },
    )
