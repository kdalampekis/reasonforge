import functools
import hashlib
import json
import operator
import sys

import numpy as np
import torch

from realworld.base import PAIRS, SEEDS, dataset
from realworld.data import TASKS, D, O, R, prepare
from realworld.vision import run


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory():
    return [
        {"path": str(p), "sha256": digest(p)}
        for p in sorted([*R.rglob("*.pt"), R / "resnet.pth"])
    ]


def seal():
    dev = {}
    for t, a in PAIRS:
        _d, val = dataset(t, a)
        deltas = []
        for seed in SEEDS:
            root = R / f"{t}-{a}"
            b = torch.load(root / f"branches-{seed}.pt", weights_only=True)
            init = torch.load(root / f"{seed}.pt", weights_only=True)
            indices = None
            for k, (h, trace) in b.items():
                assert torch.equal(h[0], init)
                ix: list = functools.reduce(
                    operator.iadd, [z["index"] for z in trace], []
                )
                assert len(set(ix)) == 320 and min(ix) >= 128
                if k.startswith("A-"):
                    if indices is None:
                        indices = ix
                    assert ix == indices
            s = []
            for key in ["fresh", "semantic"]:
                h = b["A-" + key][0][-1]
                s.append(
                    ((val.v[64:, :, 3] @ h).argmax(-1) == val.labels[64:, None])
                    .float()
                    .mean()
                    .item()
                )
            deltas.append(s[0] - s[1])
        sd = float(np.std(deltas, ddof=1))
        dev[t + "-" + a] = {
            "pairedSD": sd,
            "approxRequiredSeeds": int(np.ceil((3.58 * sd / 0.02) ** 2)),
        }
    with (O / "checkpoints.jsonl").open("x") as f:
        for row in inventory():
            f.write(json.dumps(row) + "\n")
    files = [
        *O.glob("*.py"),
        O / "methods.md",
        O / "protocol.md",
        O / "checkpoints.jsonl",
        *R.glob("*-dev/*"),
        *D.glob("downloads/*.gz"),
        *D.glob("fashion/train*"),
    ]
    data = {
        "development": dev,
        "inputs": {str(p): digest(p) for p in sorted(files)},
        "test": "official split 2 Waterbirds, Pet test.txt, CIFAR test_batch.bin, Fashion t10k MD5 bef4ecab320f06d8554ea6380940ec79 and bb300cfdad3c16e7a12a480ee83cd310",
    }
    with (O / "split_manifest.json").open("x") as f:
        json.dump(data, f, indent=1)
    print(dev)


def verify():
    from pathlib import Path

    for p, h in json.loads((O / "split_manifest.json").read_text())["inputs"].items():
        assert digest(Path(p)) == h, p
    assert inventory() == [
        json.loads(s) for s in (O / "checkpoints.jsonl").read_text().splitlines()
    ]


if __name__ == "__main__":
    if "--seal" in sys.argv:
        seal()
    else:
        verify()
        if "--final" in sys.argv:
            for kind, md in [
                ("images-idx3", "bef4ecab320f06d8554ea6380940ec79"),
                ("labels-idx1", "bb300cfdad3c16e7a12a480ee83cd310"),
            ]:
                assert (
                    hashlib.md5(
                        (D / "fashion" / f"t10k-{kind}-ubyte.gz").read_bytes()
                    ).hexdigest()
                    == md
                )
            for task in TASKS:
                prepare(task, True)
            run(True)
