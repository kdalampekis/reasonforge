import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from reasonforge.core import digest
from reasonforge.memory import atomic, lock
from reasonforge.regions.rgb import Manifest, load_rgb
from reasonforge.training import checkpoint

ROOT = Path("artifacts/vision_v6")
SEEDS = (11, 23, 37, 53, 71)
TASKS = ("waterbirds", "pets", "cifar10")


def dataset(task):
    f = Path("data") / task / "train.json"
    meta = Manifest.model_validate_json(f.read_text())
    assert meta.dataset == task
    return load_rgb(f.with_suffix(".npz"), meta)


def model(task):
    layers = []
    for a, b in [(3, 24), (24, 48), (48, 64)]:
        layers.extend(
            [
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
        )
    return nn.Sequential(
        *layers, nn.Flatten(), nn.Linear(1024, 10 if task == "cifar10" else 2)
    ).to(memory_format=torch.channels_last)


def batch(x, idx, rng):
    z = x[idx]
    z[:32] = z[:32].flip(-1)
    i, j = rng.integers(7, size=2)
    return nn.functional.pad(z, (3, 3, 3, 3), "reflect")[
        :, :, i : i + 32, j : j + 32
    ].contiguous(memory_format=torch.channels_last)


def train(task, x, y, ids, seed, out):
    tick = time.monotonic()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = model(task)
    steps = 1800 if task == "cifar10" else 1000
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    curve = []
    for _ in range(steps):
        idx = rng.choice(ids, 64)
        z = net(batch(x, idx, rng))
        loss = nn.functional.cross_entropy(z, y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        curve.append([loss.item(), (z.argmax(1) == y[idx]).float().mean().item()])
    file = out / "base.pt"
    checkpoint(net, file)
    atomic(
        out / "base.json",
        {
            "seed": seed,
            "task": task,
            "curve": curve,
            "seconds": time.monotonic() - tick,
            "sha": digest(file.read_bytes()),
        },
    )
    print(task, seed, np.mean(curve[-100:], 0), time.monotonic() - tick, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    with lock(ROOT):
        for task in TASKS:
            x, y, (ids, _, _), _ = dataset(task)
            for seed in SEEDS:
                out = ROOT / f"{task}_{seed}"
                out.mkdir(exist_ok=True)
                if not (out / "base.json").exists():
                    train(task, x, y, ids, seed, out)
