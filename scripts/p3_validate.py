"""Reproduction and secondary checks, without modifying the original runs."""

import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from fetch_idx import read
from forensics import independent, load
from image_audit import logits
from images import split, trial

from reasonforge.data import world
from reasonforge.experiment import metrics
from reasonforge.p3.domain import groups
from reasonforge.p3.learn import Update
from reasonforge.solver import exact
from reasonforge.training import network, quantize


def enumerate_masks(p: np.ndarray, j: int) -> list[int]:
    """D0 subset zeta transform identifies all possible opposite supports."""
    bad = p[np.arange(4096) ^ j] != p[j]
    idx = np.arange(4096)
    for i in range(12):
        bad |= bad[idx & ~(1 << i)]
    sufficient = ~bad[4095 ^ idx]
    minimal = sufficient.copy()
    for i in range(12):
        minimal &= ((idx & (1 << i)) == 0) | ~sufficient[idx & ~(1 << i)]
    return np.flatnonzero(minimal).tolist()


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = []
    a = Path("artifacts")
    d = world("D0")
    for file in sorted((a / "pilot_v1").glob("D0*/evidence.json")):
        e = json.loads(file.read_text())
        sha = json.loads((file.parent / "done.json").read_text())["rows"][0]["model"]
        w = load(file.parent / "I0.pt", 12, sha)
        p = exact(d.X, w).argmax(1)
        family = enumerate_masks(p, e["sample"])
        assert set(family) == {sum(1 << i for i in s) for s in e["family"]["minimal"]}
        if e["minimum"] is not None:
            assert len(e["minimum"]) == min(z.bit_count() for z in family)
    print("All ten D0 complete families checked independently", flush=True)
    for path in sorted((a / "coverage_v1").glob("*/done.json")):
        results = json.loads(path.read_text())
        for r in results:
            r.pop("curve")
            if r.get("real", {}).get("status") == "UNKNOWN":
                net = network(12, 0)
                net.load_state_dict(
                    torch.load(path.parent / "mlp.pt", weights_only=True)
                )
                w = quantize(net)
                s = r["reason"]
                x = d.X[r["sample"]]
                rng = np.random.default_rng(r["seed"])
                z = rng.integers(0, 256, (65536, 12), dtype=np.uint8)
                z[:, s] = x[s] * 255
                bad = np.flatnonzero(logits(z, w).argmax(1) != r["label"])
                r["grid"] = {"status": "UNKNOWN", "budget": len(z)}
                if len(bad):
                    witness = z[bad[0]]
                    h = witness.astype(float)
                    for i, (W, b) in enumerate(w):
                        h = h @ W.T + b * (255 * 256**i)
                        if i + 1 < len(w):
                            h = np.maximum(h, 0)
                    assert (
                        np.array_equal(h, logits(witness[None], w)[0])
                        and h.argmax() != r["label"]
                    )
                    r["grid"].update(
                        status="REFUTED", numerators=witness.tolist(), denominator=255
                    )
                print(path.parent.name, r["grid"]["status"], flush=True)
            output.append(r)
    Path("results/p3/families.json").write_text(json.dumps(output, indent=2))
    for task in ("D0", "F2"):
        d = world("D0" if task == "D0" else "D1")
        path = a / "strategies_v1" / f"{task}_11"
        inputs = json.loads((path / "inputs.json").read_text())
        parent = a / ("pilot_v1/D0_planted_11" if task == "D0" else "f2_v1/11")
        idx = np.load(parent / "splits.npz")
        for arm in ("multi", "hybrid", "preserve", "uniform"):
            net = network(d.X.shape[1], 11)
            net.load_state_dict(torch.load(parent / "I0.pt", weights_only=True))
            u = Update(
                net, torch.Tensor(d.X), torch.tensor(d.y), idx["train"], groups(d), 11
            )
            u.fit(
                arm,
                np.array(inputs["arms"][arm], int),
                np.array(inputs["pairs"]),
                tuple(inputs["reasons"][0]["fixed"]),
                60,
                d.codes == 7 * d.y,
            )
            assert np.array_equal(
                exact(d.X, quantize(net)).argmax(1), np.load(path / f"{arm}.npy")
            )
        print(task, "4 seed-11 functions reproduced", flush=True)
    d = world("D1")
    for file in sorted((a / "budget_v1").glob("*.json")):
        b = json.loads(file.read_text())
        pred = independent(d.X, load(file.with_suffix(".pt"), 64, b["model"]))
        old = np.load(a / "strategies_v1" / f"F2_{b['seed']}" / "base.npy")
        idx = np.load(a / "f2_v1" / str(b["seed"]) / "splits.npz")
        assert (
            metrics(
                d, pred, {k: idx[k] for k in ("iid", "independent", "reverse")}, old
            )
            == b["metrics"]
        )
    print("Budget checkpoints replayed", flush=True)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        raw, y = read("mnist")
        trial(Path(tmp), raw, y, split(raw), "mlp", 11, False)
        for path in Path(tmp).glob("*.npy"):
            assert np.array_equal(
                np.load(path), np.load(a / "images_v1/mnist_mlp_11_0" / path.name)
            )
    print("MNIST MLP seed 11 reproduced across all six modes")


if __name__ == "__main__":
    main()
