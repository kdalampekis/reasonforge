import csv
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

R = Path("artifacts/lr18")
O = Path("realworld")
D = Path("data")
TASKS = ["pets", "waterbirds", "cifar10", "fashion", "binary"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def extract(name, keys):
    out = {}
    with tarfile.open(D / "downloads" / name, "r:gz") as tar:
        for m in tar:
            k = m.name.removeprefix("./")
            if k in keys:
                f = tar.extractfile(m)
                assert f and m.isfile()
                out[k] = f.read()
    assert len(out) == len(keys)
    return out


def sources(task, final):
    raw = D / task / "raw"
    if task in ["pets", "waterbirds"]:
        masks = {}
        if task == "pets":
            key = "annotations/" + ("test" if final else "trainval") + ".txt"
            txt = (
                extract("annotations.tar.gz", {key})[key]
                if final
                else (raw / key).read_bytes()
            )
            rows = [
                (s.split()[0], int(s.split()[2]) - 1)
                for s in txt.decode().splitlines()
                if s and not s.startswith("#")
            ]
            keys = ["annotations/trimaps/" + s + ".png" for s, y in rows]
            masks = extract("annotations.tar.gz", set(keys))
            items = [
                ("images/" + s + ".jpg", y, -1, k, "")
                for (s, y), k in zip(rows, keys, strict=True)
            ]
            archive = "images.tar.gz"
        else:
            with (raw / "metadata.csv").open() as stream:
                items = [
                    (
                        r["img_filename"],
                        int(r["y"]),
                        2 * int(r["y"]) + int(r["place"]),
                        "",
                        r["place_filename"],
                    )
                    for r in csv.DictReader(stream)
                    if int(r["split"]) == 2 * int(final)
                ]
            archive = "waterbirds_v1.0.tar.gz"
        files = extract(archive, {v[0] for v in items}) if final else {}
        for name, y, g, k, bg in items:
            blob = files[name] if final else (raw / name).read_bytes()
            img = Image.open(io.BytesIO(blob)).convert("RGB")
            mask = None
            if k:
                mask = Image.open(io.BytesIO(masks[k]))
                if mask.size != img.size:
                    mask = None
            yield name, img, y, g, mask, bg
    else:
        if task == "cifar10":
            k = "cifar-10-batches-bin/test_batch.bin"
            blob = (
                extract("cifar-10-binary.tar.gz", {k})[k]
                if final
                else b"".join(
                    (raw / f"data_batch_{i}.bin").read_bytes() for i in range(1, 6)
                )
            )
            ar = np.frombuffer(blob, np.uint8).reshape(-1, 3073)
            x = ar[:, 1:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            labels = ar[:, 0]
        else:
            prefix = "t10k" if final else "train"

            def idx(k, n):
                path = D / "fashion" / f"{prefix}-{k}-ubyte.gz"
                return np.frombuffer(gzip.decompress(path.read_bytes()), np.uint8)[n:]

            x = idx("images-idx3", 16).reshape(-1, 28, 28)
            labels = idx("labels-idx1", 8)
        for i, (im, y) in enumerate(zip(x, labels, strict=True)):
            if task != "binary" or y < 2:
                yield (
                    f"{final}-{i}",
                    Image.fromarray(im).convert("RGB"),
                    int(y),
                    -1,
                    None,
                    "",
                )


def prepare(task, final):
    tag = "test" if final else "dev"
    path = R / f"{task}-{tag}"
    path.mkdir()
    prior = json.loads((R / f"{task}-dev/ids.json").read_text()) if final else []
    priorhash = {z[1] for z in prior}
    priorids = {z[0] for z in prior}
    donors = {z[4] for z in prior if z[4]}
    ids = []
    seen = set()
    invalid = 0
    images = []
    masks = []
    for name, img, y, g, mask, bg in sources(task, final):
        h = sha(img.tobytes())
        assert name not in priorids
        duplicate = h in seen or h in priorhash or bg in donors
        seen.add(h)
        ids.append([name, h, y, g, bg, duplicate])
        if task == "pets":
            m = (
                np.asarray(mask.resize((128, 128), Image.Resampling.NEAREST))
                if mask
                else np.zeros((128, 128), np.uint8)
            )
            if not (
                np.isin(m, [1, 2, 3]).all()
                and (m == 1).mean() > 0.02
                and (m == 2).mean() > 0.02
            ):
                invalid += 1
                m = np.zeros_like(m)
            masks.append(m)
        images.append(
            np.array(img.resize((128, 128), Image.Resampling.BILINEAR))
            if task in TASKS[:2]
            else np.array(img)
        )
    (path / "ids.json").write_text(json.dumps(ids))
    order = sorted(range(len(ids)), key=lambda i: sha(ids[i][0].encode()))
    dup = [i for i in order if ids[i][-1]]
    valid = [i for i in order if not ids[i][-1]]
    groups = (
        {"test": order}
        if final
        else {
            "train": valid[len(valid) // 10 :][:12000],
            "val": valid[: len(valid) // 10],
        }
    )
    summary = {
        "total": len(ids),
        "duplicates": len(dup),
        "invalidMasks": invalid,
        "ids": sha((path / "ids.json").read_bytes()),
    }
    for split, ix in groups.items():
        panel = [j for j, i in enumerate(ix) if not masks or masks[i].any()][
            : 128 if split == "val" else 512
        ]
        assert len(panel) == (128 if split == "val" else 512)
        np.savez(
            path / (split + ".npz"),
            x=np.stack([images[i] for i in ix]),
            mask=np.array([masks[ix[j]] for j in panel]) if masks else [],
            y=[ids[i][2] for i in ix],
            g=[ids[i][3] for i in ix],
            panel=panel,
            ix=ix,
            clean=[not ids[i][-1] for i in ix],
        )
        summary[split] = len(ix)
    print(task, tag, summary, flush=True)
    (path / "summary.json").write_text(json.dumps(summary))


if __name__ == "__main__":
    for task in TASKS:
        prepare(task, False)
