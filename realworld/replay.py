"""Independent image to decision replay of the finite certificate panels."""

import json
from collections import defaultdict

import numpy as np
import torch

from realworld.base import PAIRS, dataset, raw, standard
from realworld.data import O, R
from realworld.seal import verify
from realworld.vision import compact, device, embed, resnet


def reconstruct(x, mask, e, task):
    if task == "pets":
        view = x.copy()
        free = mask == 2
    else:
        view = np.full((len(x), x.shape[1] + 6, x.shape[2] + 6, 3), 122, dtype=np.uint8)
        view[:, 3:-3, 3:-3] = x
        free = np.ones(view.shape[:3], bool)
        free[:, 3:-3, 3:-3] = False
    h = view.shape[1]
    xx, yy = np.meshgrid(np.arange(h), np.arange(h))
    pattern = (
        np.array([190, 110, 25] if e else [32, 90, 180])
        + 35 * ((xx // (4 + e) + yy // (7 - e)) % 2)[:, :, None]
    )
    items = []
    for j in range(8 if task == "pets" else 4):
        change = free & ((j & (1 + (xx >= h // 2).astype(int))) != 0)
        a = np.where(change[:, :, :, None], pattern, view).astype(np.uint8)
        if j >= 4:
            a[mask == 1] = 127
        elif task == "pets":
            assert np.array_equal(a[mask != 2], x[mask != 2])
        else:
            assert np.array_equal(a[:, 3:-3, 3:-3], x)
        items.append(a)
    return np.stack(items, 1)


def main():
    verify()
    records = defaultdict(list)
    with (O / "formal_certificates.jsonl").open() as f:
        for line in f:
            z = json.loads(line)
            records[z["task"], z["arch"]].append(z)
    strong = resnet()
    for t, a in PAIRS:
        m = strong
        if a == "compact":
            model = compact()
            model.load_state_dict(torch.load(R / f"{t}-compact.pt", weights_only=True))
            m = model[:-1].eval().to(device)
        d, _ = dataset(t, a)
        with np.load(R / f"{t}-test/test.npz") as f:
            x = f["x"][f["panel"]]
            mask = f["mask"]
        feats = []
        for e in range(2):
            images = reconstruct(x, mask, e, t)
            z = embed(
                m, images.reshape(-1, *images.shape[2:]), 48 if a == "compact" else 128
            )
            feats.append(z.reshape(len(x), -1, z.shape[-1]))
        b = raw(t, a, "test")
        b.v = torch.tensor(np.stack(feats, 1))
        standard(b, d.mu)
        heads = torch.load(R / f"{t}-{a}/branches-19001.pt", weights_only=True)
        results = {
            (arm, j): (b.v @ h).argmax(-1).numpy()
            for arm in ["fresh", "semantic", "formal"]
            for j, h in enumerate(heads["A-" + arm][0])
        }
        assert len(records[t, a]) == 6144 * (2 if t == "pets" else 1)
        for item in records[t, a]:
            p = item["pred"]
            assert (
                results[item["arm"], item["round"]][
                    item["panel"], item["env"], : len(p)
                ].tolist()
                == p
            )
            bad = {i for i, val in enumerate(p) if val != p[0]}
            sr = {s for s in range(len(p)) if all(s & j for j in bad)}
            for pool, key in [(sr, "sufficient"), (bad, "necessary")]:
                assert set(item[key]) == {
                    s for s in pool if not any(j != s and j & s == j for j in pool)
                }
        print(t, a, len(records[t, a]), flush=True)


if __name__ == "__main__":
    main()
