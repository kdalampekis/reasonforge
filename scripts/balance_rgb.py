import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from images import scores
from torch.nn import functional as F

from reasonforge.core import digest
from reasonforge.memory import atomic, lock
from reasonforge.regions.rgb import Manifest, load_rgb, rgb_model
from reasonforge.training import checkpoint


def run(task, x, y, train, dev, g, seed, out):
    path = Path(f"artifacts/rgb_v5/{task}_{seed}")
    base = rgb_model(2)
    assert (
        digest((path / "parent.pt").read_bytes())
        == json.loads((path / "done.json").read_text())["rows"][0]["sha"]
    )
    base.load_state_dict(torch.load(path / "parent.pt", weights_only=True))
    rows = []
    for arm in (
        ["frequency", "class", "oracle"]
        if task == "waterbirds"
        else ["frequency", "class"]
    ):
        tick = time.perf_counter()
        rng = np.random.default_rng(seed + 101)
        group = (
            y.numpy() * 2 + g
            if arm == "oracle"
            else y.numpy()
            if arm == "class"
            else np.zeros(len(y), int)
        )
        pools = [train[group[train] == i] for i in np.unique(group[train])]
        net = copy.deepcopy(base)
        opt = torch.optim.AdamW(net.parameters(), lr=0.001)
        trace = []
        for _ in range(180):
            idx = rng.permutation(
                np.concatenate([rng.choice(p, 64 // len(pools)) for p in pools])
            )
            image = x[idx]
            image[:32] = image[:32].flip(-1)
            loss = F.cross_entropy(net(image), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            trace.append(loss.item())
        file = out / f"{arm}.pt"
        checkpoint(net, file)
        p = scores(net, x[dev]).argmax(1).numpy()
        labels = y[dev].numpy()
        correct = labels == p
        recall = [float(correct[labels == c].mean()) for c in (0, 1)]
        groups = (
            [
                float(correct[(labels == c) & (g[dev] == a)].mean())
                for c in (0, 1)
                for a in (0, 1)
            ]
            if task == "waterbirds"
            else []
        )
        rows.append(
            {
                "method": arm,
                "sha": digest(file.read_bytes()),
                "accuracy": float(correct.mean()),
                "balanced": float(np.mean(recall)),
                "recall": recall,
                "groups": groups,
                "worst": min(groups or recall),
                "seconds": time.perf_counter() - tick,
                "curve": trace,
            }
        )
        print(task, seed, arm, rows[-1]["balanced"], rows[-1]["worst"], flush=True)
    atomic(out / "done.json", {"task": task, "seed": seed, "rows": rows})


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/balance_v5")
    with lock(root):
        for task in ("pets", "waterbirds"):
            file = Path(f"data/{task}/train.json")
            x, y, (train, repair, dev), g = load_rgb(
                file.with_suffix(".npz"), Manifest.model_validate_json(file.read_text())
            )
            for seed in (11, 23, 37, 53, 71):
                out = root / f"{task}_{seed}"
                if (out / "done.json").exists():
                    continue
                out.mkdir(exist_ok=True)
                run(task, x, y, train, dev, g, seed, out)
