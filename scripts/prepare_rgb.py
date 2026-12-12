"""Convert local official training files without opening test images or unpickling data."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from reasonforge.core import array_id, digest
from reasonforge.memory import atomic
from reasonforge.regions.rgb import Manifest, load_rgb


def prepare(root: Path, name: str) -> None:
    src = root / "raw"
    meta = json.loads((src / "provenance.json").read_text())
    if not meta["origin"].strip() or not meta["license"].strip():
        raise ValueError("missing provenance")
    images = []
    labels = []
    groups = []
    paths = []
    hashes = {}

    def verified(relative):
        path = (src / relative).resolve()
        if not path.is_relative_to(src.resolve()):
            raise ValueError("outside data root")
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        hashes[relative] = sha
        if sha != meta["sha256"][relative]:
            raise ValueError("file hash")
        return path

    def add(relative, y, g):
        with Image.open(verified(relative)) as image:
            images.append(
                np.array(
                    ImageOps.exif_transpose(image)
                    .convert("RGB")
                    .resize((32, 32), Image.Resampling.BILINEAR)
                )
            )
        labels.append(y)
        groups.append(g)
        paths.append(relative)

    if name == "cifar10":
        for i in range(1, 6):
            name_i = f"data_batch_{i}.bin"
            batch = np.fromfile(verified(name_i), dtype=np.uint8).reshape(10000, 3073)
            images.extend(batch[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
            labels.extend(batch[:, 0].tolist())
            groups.extend([-1] * 10000)
            paths.extend([f"{name_i}#{j}" for j in range(10000)])
    elif name == "pets":
        for line in verified("annotations/trainval.txt").read_text().splitlines():
            if line and not line.startswith("#"):
                stem, _, species, _ = line.split()
                add(f"images/{stem}.jpg", int(species) - 1, -1)
    elif name == "waterbirds":
        with verified("metadata.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["split"] == "0":
                    add(row["img_filename"], int(row["y"]), int(row["place"]))
    else:
        raise ValueError(name)
    if len(paths) != len(set(paths)):
        raise ValueError("duplicate path")
    file = root / "train.npz"
    if file.exists() or file.with_suffix(".json").exists():
        raise FileExistsError(file)
    tmp = root / "staged.npz"
    np.savez(
        tmp,
        rgb=np.stack(images),
        label=np.array(labels),
        source=np.array([array_id(im) for im in images]),
        group=np.array(groups),
    )
    m = Manifest(
        dataset=name,
        split="train",
        origin=meta["origin"],
        license=meta["license"],
        sha256=digest(tmp.read_bytes()),
    )
    load_rgb(tmp, m)
    tmp.rename(file)
    atomic(root / "provenance.json", {"files": hashes, "rows": paths})
    atomic(file.with_suffix(".json"), m.model_dump())


if __name__ == "__main__":
    for name in ("pets", "cifar10", "waterbirds"):
        root = Path("data") / name
        if not (root / "raw/provenance.json").exists():
            print(name, "NO_LOCAL_PROVENANCE")
        elif (root / "train.json").exists():
            print(name, "EXISTING_MANIFEST")
        else:
            prepare(root, name)
