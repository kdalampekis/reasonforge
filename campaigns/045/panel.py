import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from common import ARCH, ROOT, TASKS, generate, seed, seeds, write
from torch import nn


def train(d):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    public: dict = {}
    private = {}
    for ti, t in enumerate(TASKS):
        x, y, u, perm, raw, e = generate(d, t)
        for ai, a in enumerate(ARCH):
            j = ti * 2 + ai
            torch.manual_seed(seed(d, "init", a=a))
            layers = []
            prev = 16
            for dim in [96, 48, 24] if ai else [32, 16]:
                layers.extend([nn.Linear(prev, dim), nn.Tanh() if ai else nn.ReLU()])
                prev = dim
            model = nn.Sequential(*layers, nn.Linear(prev, 2))
            optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
            tr = torch.tensor(x[:4096], dtype=torch.float32)
            labels = torch.tensor(y[:4096])
            losses = []
            batches = np.random.default_rng(seed(d, "batches")).integers(
                4096, size=(300, 128)
            )
            for b in batches:
                loss = nn.functional.cross_entropy(model(tr[b]), labels[b])
                optim.zero_grad()
                loss.backward()
                optim.step()
                losses.append(loss.item())
            w = np.concatenate(
                [p.detach().numpy().reshape(-1) for p in model.parameters()]
            ).astype(float)
            assert np.isfinite(w).all()
            public[f"w{j}"] = w
            public[f"x{j}"] = x[-16:] @ (1 << np.arange(16))
            for name, val in [
                ("loss", losses),
                ("perm", perm),
                ("raw", raw),
                ("u", u),
                ("y", y),
                ("errors", e),
            ]:
                private[f"{name}{j}"] = val
    np.savez(d / "opaque.npz", **public)
    np.savez_compressed(d / "private.npz", **private, batches=batches)


def main(d):
    phase, block = d.name.split("-")
    assert phase in ("dev", "confirm") and 1 <= int(block) <= (
        4 if phase == "dev" else 20
    )
    if phase == "confirm":
        assert (ROOT / "lock.json").is_file()
    write(d / "seeds.json", seeds(phase, int(block)))
    start = time.monotonic()
    train(d)
    print("training", time.monotonic() - start, flush=True)
    for r in range(2):
        for p in range(4) if (int(block) + r) % 2 == 0 else reversed(range(4)):
            subprocess.run(
                [sys.executable, "-B", "campaigns/045/live.py", str(d), str(p), str(r)],
                check=True,
            )
    subprocess.run(
        [sys.executable, "-B", "campaigns/045/census.py", str(d)], check=True
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
