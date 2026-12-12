import json
from pathlib import Path

import numpy as np
import torch
from fetch_idx import read
from image_diagnosis import diagnose, parent
from images import model, scores
from torch import nn
from torch.nn import functional as F

from reasonforge.core import digest
from reasonforge.lab.patches import integer_scores
from reasonforge.memory import atomic


def main() -> None:
    torch.set_num_threads(2)
    for task in ("mnist", "fashion"):
        raw, y = read(task)
        for seed in (11, 23, 37, 53, 71):
            root = Path(f"artifacts/native_v4/{task}_{seed}")
            data = json.loads((root / "done.json").read_text())
            name = f"{task}_cnn_{seed}_0"
            _, meta = parent(name)
            repair = meta["sources"]["repair"]
            dev = meta["sources"]["dev"]
            u = F.pad(torch.Tensor(raw[repair][:, None]) / 255, (2, 2, 2, 2))
            v = torch.tensor(y[repair], dtype=torch.long)
            grad = diagnose(name, u, v, seed)
            for k, pair in grad["gradients"].items():
                assert np.allclose(pair, data["diagnosis"]["gradients"][k], atol=0.0001)
            for row in data["rows"]:
                arm = row["method"]
                path = root / f"{arm}.pt"
                net = (
                    model("cnn")
                    if arm != "shallow"
                    else nn.Sequential(
                        nn.Conv2d(1, 12, 3, padding=1),
                        nn.ReLU(),
                        nn.AvgPool2d(2),
                        nn.Flatten(),
                        nn.Linear(3072, 10),
                    )
                )
                assert digest(path.read_bytes()) == row["sha"]
                net.load_state_dict(torch.load(path, weights_only=True))
                z = F.pad(torch.Tensor(raw[dev][:, None]) / 255, (2, 2, 2, 2))
                assert (
                    float(
                        (scores(net, z).argmax(1) == torch.tensor(y[dev]))
                        .float()
                        .mean()
                    )
                    == row["accuracy"]
                )
                grid = torch.cat(
                    [
                        F.pad(
                            u[row["ids"], :, 2:-2, 2:-2], (2 + j, 2 - j, 2 + i, 2 - i)
                        )
                        for i in range(-2, 3)
                        for j in range(-2, 3)
                    ]
                )
                pred = np.concatenate(
                    [integer_scores(net, b) for b in grid.split(16)]
                ).argmax(1)
                assert np.array_equal(pred.reshape(5, 5, 8), row["pred"])
            atomic(root / "gradient64.json", grad)
            print(task, seed, flush=True)


if __name__ == "__main__":
    main()
