import json
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case
from images import scores
from transfer import admissions

from reasonforge.core import bits, digest
from reasonforge.data import world
from reasonforge.lab.operators import checked_summary
from reasonforge.lab.patches import integer_scores
from reasonforge.memory import atomic
from reasonforge.regions.rgb import Manifest, load_rgb, rgb_model
from reasonforge.solver import exact
from reasonforge.training import network, quantize


def read(p):
    return json.loads(Path(p).read_text())


def replay_rgb(task):
    file = Path(f"data/{task}/train.json")
    x, y, (train, repair, dev), _g = load_rgb(
        file.with_suffix(".npz"), Manifest.model_validate_json(file.read_text())
    )
    assert not set(train) & set(dev) and not set(repair) & set(dev)
    net = rgb_model(10 if task == "cifar10" else 2)
    for kind in ("rgb", "balance"):
        if kind == "balance" and task == "cifar10":
            continue
        for seed in (11, 23, 37, 53, 71):
            root = Path(f"artifacts/{kind}_v5/{task}_{seed}")
            record = read(root / "done.json")
            for row in record["rows"]:
                arm = row["method"]
                path = root / f"{arm}.pt"
                assert digest(path.read_bytes()) == row["sha"]
                net.load_state_dict(torch.load(path, weights_only=True))
                p = scores(net, x[dev]).argmax(1)
                assert row["accuracy"] == float((p == y[dev]).numpy().mean())
                if kind != "rgb":
                    continue
                archive = np.load(root / f"{arm}.npz")
                assert np.array_equal(p.numpy(), archive["logits"].argmax(1))
                ids = record["ids"]
                assert set(ids) <= set(repair)
                grid = []
                for i in range(16):
                    z = x[ids].clone()
                    if i & 1:
                        z[:, :, :3] = 128 / 255
                    if i & 2:
                        z[:, :, -3:] = 128 / 255
                    if i & 4:
                        z[:, :, 3:-3, :3] = 128 / 255
                    if i & 8:
                        z[:, :, 3:-3, -3:] = 128 / 255
                    grid.append(z)
                pred = (
                    np.concatenate(
                        [integer_scores(net, t) for t in torch.cat(grid).split(32)]
                    )
                    .argmax(1)
                    .reshape(16, -1)
                )
                assert np.array_equal(pred, archive["dyadic"])
                for col, (keep, flips) in zip(pred.T, row["proofs"], strict=True):
                    bad = set(map(int, np.flatnonzero(col != col[0])))
                    assert all(keep & j for j in bad)
                    assert all(
                        any((j & keep) == 1 << i for j in bad)
                        for i in range(4)
                        if keep >> i & 1
                    )
                    assert set(flips) == {
                        j for j in bad if not any(i != j and i & j == i for i in bad)
                    }
    print(task, "replayed", flush=True)


def replay_seed(seed):
    x = bits(14)
    a = np.load(f"artifacts/acquire_v4/majority_{seed}/inputs.npz")
    old = a["old"]
    X = x[:, a["perm"]]
    y = np.array([int(i & 3 == 3 or i & 12 == 12) for i in range(len(x))])
    valid = x[:, :8] @ (1 << np.arange(8))
    shifted = (
        (world("D0").split[valid] == "dev")
        & ((x[:, 8:11].sum(1) >= 2) != y)
        & ((x[:, 11:].sum(1) >= 2) != y)
    )
    net = network(14, seed)

    def events(rows):
        for u, v, ok, hit in rows:
            assert old[u] == y[u] and bool(valid[u] == valid[v]) == ok
            assert bool(ok and old[v] != y[v]) == hit

    path = Path(f"artifacts/factor_v5/{seed}")
    d = read(path / "done.json")
    for r in d["rows"]:
        events([[u, v, ok, hit] for u, v, _, ok, hit in r["events"]])
        f = path / (r["method"] + ".pt")
        assert digest(f.read_bytes()) == r["sha"]
        net.load_state_dict(torch.load(f, weights_only=True))
        pred = exact(X, quantize(net)).argmax(1)
        assert (pred[shifted] == y[shifted]).mean() == r["accuracy"]
    for policy in read("configs/local_science.json")["policies"]:
        folder = Path(f"artifacts/local_v5/{policy}/{seed}")
        run = read(folder / "record.json")
        events(run["examples"])
        assert (
            checked_summary(folder / "lab/summary.json").model_dump(mode="json")
            == run["ranking"]
        )
        if policy in ("single", "team", "memory"):
            events(read(f"artifacts/menu_v5/{policy}/{seed}/done.json")["examples"])
            for i in range(1, 10):
                answer = json.loads(read(folder / f"response_{i}.json")["response"])
                packet = json.loads(read(folder / f"request_{i}.json")["prompt"])
                assert answer["action"] in packet["choices"]
                if policy != "memory":
                    assert packet["history"] == []
    c = load_case(seed)
    root = Path(f"artifacts/env_v5/{seed}")
    record = read(root / "done.json")
    for k, layer in enumerate(record["layers"]):
        h = exact(c.d.X, quantize(c.parent)[:k]).clip(min=0)
        for task in ("balanced", "full"):
            best = layer[task][-1]
            p = np.array(best["pred"])
            assert not np.ptp(p[c.g], axis=1).any()
            seen: dict = {}
            for z, b in zip(np.column_stack((h, c.d.X[:, best["subset"]])), p):
                assert seen.setdefault(z.tobytes(), b) == b
            ids = (
                read("results/next/balanced.json")[[11, 23, 37, 53, 71].index(seed)][
                    "balanced"
                ]["required"]
                if task == "balanced"
                else np.arange(len(p))
            )
            assert np.array_equal(p[ids], c.d.y[ids])
    for name, domain in (("D0", c.d), ("D4", admissions())):
        root = Path(f"artifacts/classifier_v5/{name}_{seed}")
        meta = read(root / "done.json")
        assert digest((root / "joint.npz").read_bytes()) == meta["sha"]
        for model in meta["rows"]:
            q = np.load(root / "joint.npz")[model["method"]]
            assert (q > 0).all() and np.isclose(q.sum(), 1)
            mask = domain.split == "dev"
            assert (q.argmax(1)[mask] == domain.y[mask]).mean() == model["accuracy"]
    print(seed, "replayed", flush=True)


def main() -> None:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    for seed in (11, 23, 37, 53, 71):
        replay_seed(seed)
    for name in ("pets", "waterbirds", "cifar10"):
        replay_rgb(name)
    checks = {}
    for name in ("local", "menu", "factor", "env", "rgb", "balance", "classifier"):
        for f in Path(f"artifacts/{name}_v5").rglob("*"):
            if f.suffix in (".pt", ".npz", ".json", ".jsonl"):
                checks[str(f)] = digest(f.read_bytes())
    atomic(Path("results/integration/hashes.json"), checks)
    print(len(checks))


if __name__ == "__main__":
    main()
