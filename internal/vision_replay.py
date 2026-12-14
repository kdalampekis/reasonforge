"""Verify recorded decisions with direct end-to-end CNN inference."""

import json

import numpy as np
import torch

from internal.vision import ROOT, SEEDS, TASKS, explain, load, variants


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    count = 0
    for task in TASKS:
        for seed in SEEDS:
            d = ROOT / f"{task}_{seed}"
            m, X, y, ids, _, digest = load(task, seed, "dev")
            assert json.loads((d / "training.json").read_text())["sha"] == digest
            raw = np.load(d / "dev.npz")
            assert np.array_equal(raw["ids"], ids)
            pattern = variants(task, X)
            fam = json.loads((d / "families.json").read_text())
            for name in ["parent", "target", "random", "ordinary", "full"]:
                if name != "parent":
                    m[-1].load_state_dict(
                        torch.load(d / f"{name}.pt", weights_only=True)
                    )
                for key, v in [(name, pattern), (name + "Natural", X)]:
                    pred = torch.cat([m(b) for b in v.split(64)]).argmax(1).numpy()
                    assert np.array_equal(raw[key], pred)
                    count += len(v)
                assert explain(raw[name], y.numpy())[1] == fam[name]
    print(count, "decisions matched")


if __name__ == "__main__":
    run()
