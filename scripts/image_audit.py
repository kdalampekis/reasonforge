"""Exact local patch reasons and float checkpoint replay."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from fetch_idx import read
from images import model, paint, scores

from reasonforge.core import digest
from reasonforge.memory import atomic, lock
from reasonforge.solver import Layers
from reasonforge.training import quantize


def logits(X: np.ndarray, layers: Layers) -> np.ndarray:
    if X.dtype != np.uint8:
        raise ValueError("native intensities")
    a = X.astype(np.int64)
    bound = 255
    for k, (w, b) in enumerate(layers):
        scale = 255 * 256**k
        bound = bound * w.shape[1] * int(np.abs(w).max()) + scale * int(np.abs(b).max())
        if bound >= 2**63:
            raise OverflowError
        a = a @ w.T + scale * b
        if k + 1 < len(layers):
            a = np.maximum(a, 0)
    return a


def local_minimum(pred: np.ndarray) -> np.ndarray:
    if pred.shape[0] != 8:
        raise ValueError("codes")
    out = np.full(pred.shape[1], -1, int)
    for size in range(4):
        for S in combinations(range(3), size):
            mask = sum(1 << i for i in S)
            ok = (pred[(np.arange(8) & mask) == 0] == pred[0]).all(0)
            out[(out < 0) & ok] = mask
    assert np.all(out >= 0)
    return out


def main() -> None:
    torch.set_num_threads(2)
    root = Path("artifacts/image_audit_v1")
    with lock(root):
        for name in ("mnist", "fashion"):
            raw, y = read(name)
            for file in sorted(Path("artifacts/images_v1").glob(name + "*/done.json")):
                p = file.parent
                data = json.loads(file.read_text())
                sources = data["sources"]
                ids = np.concatenate(list(sources.values()))
                assert len(np.unique(ids)) == len(ids)
                assert len(np.unique(raw[ids].reshape(len(ids), -1), axis=0)) == len(
                    ids
                )
                idx = sources["dev"]
                z = torch.nn.functional.pad(
                    torch.Tensor(raw[idx][:, None]) / 255, (2, 2, 2, 2)
                )
                for row in data["rows"]:
                    mode = row["mode"]
                    key = p.name + "_" + mode
                    path = root / (key + ".json")
                    if path.exists():
                        continue
                    checkpoint = p / (mode + ".pt")
                    assert digest(checkpoint.read_bytes()) == row["sha"]
                    net = model(data["architecture"])
                    net.load_state_dict(torch.load(checkpoint, weights_only=True))
                    pred = np.load(p / (mode + ".npy"))
                    codes = [
                        paint(z, torch.full((len(idx),), 0 if mode == "crop" else c))
                        for c in range(8)
                    ]
                    fp = np.stack([scores(net, x).argmax(1).numpy() for x in codes])
                    assert np.array_equal(pred, fp)
                    assert (
                        pred[7 * (1 - y[idx] % 2), np.arange(len(idx))] == y[idx]
                    ).mean() == row["reverse"]
                    audit = {"key": key, "hash": row["sha"], "vary": row["vary"]}
                    if data["architecture"] == "mlp" and not data["clean"]:
                        native = (
                            (torch.cat(codes) * 255)
                            .round()
                            .byte()
                            .numpy()
                            .reshape(-1, 1024)
                        )
                        w = quantize(net)
                        q = logits(native, w).argmax(1).reshape(8, -1)
                        masks = local_minimum(q)
                        counts = np.bincount(
                            [int(i).bit_count() for i in masks], minlength=4
                        )
                        audit.update(
                            disagreements=int((pred != q).sum()),
                            sizes=counts.tolist(),
                            deploy=digest(q.tobytes()),
                        )
                        np.savez(path.with_suffix(".npz"), dev=idx, pred=q, masks=masks)
                    atomic(path, audit)
                print(p.name, "replayed", len(data["rows"]), flush=True)


if __name__ == "__main__":
    main()
