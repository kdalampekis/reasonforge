import json
from collections import defaultdict

import numpy as np
import torch
from torch.nn.functional import normalize

from realworld.base import SEEDS, dataset, raw, standard
from realworld.data import O, R
from realworld.evaluate import save
from realworld.vision import embed, resnet


def main():
    path = R / "pets-test/test.npz"
    with np.load(path) as f:
        x = f["x"][f["panel"]]
        m = f["mask"]
    d, _ = dataset("pets", "resnet")
    b = standard(raw("pets", "resnet", "test"), d.mu)
    other = x.copy()
    for i, k in enumerate(b.ix[b.panel]):
        grid = np.random.default_rng(181900 + int(k)).integers(
            256, size=(8, 8, 3), dtype=np.uint8
        )
        other[i][m[i] == 2] = grid.repeat(16, 0).repeat(16, 1)[m[i] == 2]
    assert np.array_equal(other[m != 2], x[m != 2])
    z = normalize(torch.tensor(embed(resnet(), other, 128)) - d.mu, dim=1) * 4
    z = torch.cat([z, torch.ones(len(z), 1)], 1)
    shifted = []
    groups = defaultdict(list)
    for seed in SEEDS:
        branches = torch.load(R / f"pets-resnet/branches-{seed}.pt", weights_only=True)
        for name, (h, _) in branches.items():
            if name.startswith("A-"):
                for j in [0, 5]:
                    shifted.append(
                        {
                            "arm": name,
                            "seed": seed,
                            "round": j,
                            "accuracy": float(
                                ((z @ h[j]).argmax(-1) == b.labels).float().mean()
                            ),
                        }
                    )
        if seed == SEEDS[0]:
            logits = {
                (arm, j): (b.v @ heads[0][j]).numpy()
                for arm, heads in branches.items()
                if arm in ["A-fresh", "A-semantic", "A-formal"]
                for j in [0, 1, 3, 5]
            }
    if not (O / "unseen.csv").exists():
        save("unseen", shifted)
    else:
        import csv

        with (O / "unseen.csv").open() as old:
            assert list(csv.DictReader(old)) == [
                {k: str(v) for k, v in r.items()} for r in shifted
            ]
    with (O / "formal_certificates.jsonl").open() as f:
        for row in map(json.loads, f):
            if row["task"] != "pets" or row["arch"] != "resnet":
                continue
            arm, j, i, e = [row[k] for k in ["arm", "round", "panel", "env"]]
            pred = np.array(row["pred"])
            if len(pred) == 8:
                sr = row["sufficient"]
                groups[arm, j, 8].append(
                    [
                        len(sr) > 1,
                        all(k & 4 for k in sr),
                        any(k in [1, 2, 3] for k in sr),
                        sr == [0],
                    ]
                )
            else:
                z = logits["A-" + arm, j][i, e, :, pred[0]]
                top = int(abs(z[1:3] - z[0]).argmax() + 1)
                fail = pred != row["label"]
                probability = [
                    np.dot(fail, [(1 - q) ** 2, q * (1 - q), q * (1 - q), q * q])
                    for q in [0.25, 0.75]
                ]
                groups[arm, j, 4].append(
                    [
                        bool(row["necessary"]),
                        bool(row["necessary"]) and top not in row["necessary"],
                        *probability,
                        max(probability),
                        fail[0],
                    ]
                )
    rows = []
    for (arm, j, n), v in groups.items():
        keys = (
            ["alternative", "requiresFG", "background", "constant"]
            if n == 8
            else ["unstable", "topMiss", "risk25", "risk75", "worstRisk", "anchorError"]
        )
        print(arm, j, n, np.round(np.mean(v, 0), 4))
        for k, x0 in zip(keys, np.mean(v, 0), strict=True):
            rows.append({"arm": arm, "round": j, "n": n, "metric": k, "value": x0})
    save("diagnostics", rows)


if __name__ == "__main__":
    main()
