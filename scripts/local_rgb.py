import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from reasonforge.core import digest
from reasonforge.memory import atomic, lock
from reasonforge.regions.rgb import Manifest, load_rgb, rgb_model
from reasonforge.training import checkpoint


def main() -> None:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/rgb_v3")
    with lock(root):
        for name in ("pets", "cifar10", "waterbirds"):
            path = Path("data") / name / "train.json"
            if not path.exists():
                print(name, "NO_LOCAL_TRAIN_MANIFEST")
                continue
            meta = Manifest.model_validate_json(path.read_text())
            if meta.dataset != name:
                raise ValueError("dataset")
            x, y, (train, repair, dev), group = load_rgb(path.with_suffix(".npz"), meta)
            for seed in (11, 23, 37, 53, 71):
                tick = time.perf_counter()
                out = root / f"{name}_{meta.sha256}_{seed}"
                if (out / "done.json").exists():
                    continue
                out.mkdir()
                torch.manual_seed(seed)
                net = rgb_model(10 if name == "cifar10" else 2)
                opt = torch.optim.AdamW(net.parameters(), lr=0.001)
                loss = []
                for _ in range(100):
                    idx = train[torch.randint(len(train), (64,)).numpy()]
                    ce = F.cross_entropy(net(x[idx]), y[idx])
                    opt.zero_grad()
                    ce.backward()
                    opt.step()
                    loss.append(ce.item())
                checkpoint(net, out / "base.pt")
                with torch.no_grad():
                    p = torch.cat(
                        [
                            net(x[i]).argmax(1)
                            for i in np.array_split(dev, max(1, len(dev) // 64))
                        ]
                    )
                correct = (p == y[dev]).numpy()
                groups = {}
                if name == "waterbirds":
                    for c in (0, 1):
                        for b in (0, 1):
                            m = (group[dev] == b) & (y[dev].numpy() == c)
                            groups[f"{c}_{b}"] = (
                                float(correct[m].mean()) if m.any() else None
                            )
                atomic(
                    out / "done.json",
                    {
                        "meta": meta.model_dump(),
                        "seed": seed,
                        "groups": groups,
                        "seconds": time.perf_counter() - tick,
                        "accuracy": float(correct.mean()),
                        "loss": loss,
                        "sha": digest((out / "base.pt").read_bytes()),
                        "repair": repair.tolist(),
                    },
                )


if __name__ == "__main__":
    main()
