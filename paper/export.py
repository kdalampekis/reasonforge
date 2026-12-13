"""Run from the archive root only. Never needed for the portable replay."""

import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

out = Path(__file__).parent / "reproduction"
results = Path("results/mechanism")
manifest = json.loads((results / "hashes.json").read_text())
origins: dict[str, str] = {}


def checked(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest[str(path)]:
        raise ValueError(path)
    origins[str(path)] = digest
    return path


arrays = {}
for seed in range(101, 121):
    root = Path("artifacts/mechanism_v8") / str(seed)
    with np.load(checked(root / "inputs.npz")) as data:
        for name in data.files:
            arrays[f"{seed}/{name}"] = data[name]
    for arch in ("deep", "original"):
        state = torch.load(
            checked(root / arch / "parent.pt"), weights_only=True, map_location="cpu"
        )
        for key, t in state.items():
            arrays[f"{seed}/{arch}/{key}"] = t.numpy()
np.savez_compressed(out / "parents.npz", **arrays)
(out / "origins.json").write_text(json.dumps(origins, indent=2, sort_keys=True) + "\n")
copyfile(results / "anchors.csv", out / "anchors.csv")
copyfile("docs/decisions/039-mechanism.md", out / "protocol.md")
for source, target, fields, keep in [
    (
        "branches",
        "family",
        ["seed", "method", "shift"],
        lambda r: r["arch"] == "deep" and r["method"] in ("pool_mean", "pool_preserve"),
    ),
    (
        "paired",
        "reported",
        None,
        lambda r: (
            r["contrast"] == "discovery"
            or (
                r["arch"] == "deep"
                and r["contrast"] == "pool_preserve minus pool_mean"
                and r["metric"] == "shift"
            )
        ),
    ),
]:
    with (
        (results / f"{source}.csv").open() as f,
        (out / f"{target}.csv").open("w", newline="") as g,
    ):
        rows = csv.DictReader(f)
        writer = csv.DictWriter(
            g,
            fields or rows.fieldnames or [],
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(filter(keep, rows))
