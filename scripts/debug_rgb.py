import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from images import scores
from torch.nn import functional as F

from reasonforge.core import digest
from reasonforge.discovery.search import explain
from reasonforge.lab.patches import integer_scores
from reasonforge.memory import atomic, lock
from reasonforge.regions.rgb import Manifest, load_rgb, rgb_model
from reasonforge.training import checkpoint


def edit(x, code):
    z = x.clone()
    for k, view in enumerate(
        (z[:, :, :3, :], z[:, :, 29:, :], z[:, :, 3:29, :3], z[:, :, 3:29, 29:])
    ):
        view[(code >> k) & 1 == 1] = 128 / 255
    return z


def trial(out, parent, seed, x, y, train, repair, dev, g, task):
    start = time.perf_counter()
    data = json.loads((parent / "done.json").read_text())
    base = rgb_model(10 if task == "cifar10" else 2)
    assert digest((parent / "base.pt").read_bytes()) == data["sha"]
    base.load_state_dict(torch.load(parent / "base.pt", weights_only=True))
    ids = repair[(scores(base, x[repair]).argmax(1) == y[repair]).numpy()][:8]
    assert len(ids) == 8
    domain = edit(x[ids].repeat(16, 1, 1, 1), torch.arange(16).repeat_interleave(8))
    rows = []
    for arm in ("parent", "continued", "border"):
        net = copy.deepcopy(base)
        rng = np.random.default_rng(seed + 301)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0005)
        curve = []
        for _ in range(0 if arm == "parent" else 40):
            idx = rng.choice(train, 64)
            image = x[idx]
            other = edit(image, torch.tensor(rng.integers(16, size=64)))
            z = net(image)
            pred = net(other)
            loss = F.cross_entropy(z, y[idx])
            if arm == "border":
                loss = 0.5 * (loss + F.cross_entropy(pred, y[idx])) + 0.1 * F.mse_loss(
                    z, pred
                )
            opt.zero_grad()
            loss.backward()
            opt.step()
            curve.append(loss.item())
        file = out / f"{arm}.pt"
        checkpoint(net, file)
        logits = scores(net, x[dev])
        p = logits.argmax(1)
        correct = (p == y[dev]).numpy()
        masked = scores(net, edit(x[dev], torch.full((len(dev),), 15))).argmax(1)
        labels = y[dev].numpy()
        q = (
            np.concatenate([integer_scores(net, b) for b in domain.split(16)])
            .argmax(1)
            .reshape(16, 8)
        )
        proofs = [explain(np.arange(16), col != col[0], 4) for col in q.T]
        groups = {}
        if task == "waterbirds":
            for c in (0, 1):
                for b in (0, 1):
                    m = (labels == c) & (g[dev] == b)
                    groups[f"{c}_{b}"] = [
                        int(m.sum()),
                        float(correct[m].mean()) if m.any() else None,
                    ]
        row = {
            "method": arm,
            "sha": digest(file.read_bytes()),
            "accuracy": float(correct.mean()),
            "balanced": float(
                np.mean([correct[labels == c].mean() for c in np.unique(labels)])
            ),
            "masked": float((masked.numpy() == labels).mean()),
            "flips": int((masked != p).sum()),
            "sensitive": int((q != q[0]).any(0).sum()),
            "groups": groups,
            "proofs": proofs,
            "curve": curve,
        }
        if groups and all(v[0] for v in groups.values()):
            row["worst"] = min(v[1] for v in groups.values() if v[1] is not None)
        np.savez_compressed(
            out / f"{arm}.npz", logits=logits.numpy(), masked=masked.numpy(), dyadic=q
        )
        rows.append(row)
    assert rows[0]["accuracy"] == data["accuracy"]
    atomic(
        out / "done.json",
        {
            "parent": data["sha"],
            "seed": seed,
            "task": task,
            "ids": ids.tolist(),
            "sizes": list(map(len, (train, repair, dev))),
            "rows": rows,
            "seconds": time.perf_counter() - start,
        },
    )
    print(task, seed, [r["accuracy"] for r in rows], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/rgb_v5")
    with lock(root):
        for task in ("waterbirds", "pets", "cifar10"):
            path = Path(f"data/{task}/train.json")
            if not path.exists():
                continue
            meta = Manifest.model_validate_json(path.read_text())
            x, y, (train, repair, dev), g = load_rgb(path.with_suffix(".npz"), meta)
            for seed in (11, 23, 37, 53, 71):
                parent = Path(f"artifacts/rgb_v3/{task}_{meta.sha256}_{seed}")
                out = root / f"{task}_{seed}"
                if (out / "done.json").exists() or not (parent / "done.json").exists():
                    continue
                out.mkdir(exist_ok=True)
                trial(out, parent, seed, x, y, train, repair, dev, g, task)
