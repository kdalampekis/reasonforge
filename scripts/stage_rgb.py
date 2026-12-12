"""Extract named training files only. No tar member is extracted via its embedded path."""

import csv
import hashlib
import sys
import tarfile
from pathlib import Path

from prepare_rgb import prepare

from reasonforge.memory import atomic

URLS = {
    "pets": "https://www.robots.ox.ac.uk/~vgg/data/pets/data/",
    "waterbirds": "https://huggingface.co/datasets/pangwei/wilds-waterbirds/resolve/9df26fc8b17c3e54650b0ee634ab2d7804c638f1/waterbirds_v1.0.tar.gz",
    "cifar10": "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
}
SHA256 = {
    "annotations.tar.gz": "52425fb6de5c424942b7626b428656fcbd798db970a937df61750c0f1d358e91",
    "images.tar.gz": "67195c5e1c01f1ab5f9b6a5d22b8c27a580d896ece458917e61d459337fa318d",
    "cifar-10-binary.tar.gz": "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd",
    "waterbirds_v1.0.tar.gz": "395444bbd7ca02036173877d72f9e818031e577d44b79e0fda7794c5e0072cc4",
}
TERMS = {
    "pets": "Oxford-IIIT Pet, CC BY-SA 4.0 per source page. Original owners retain image copyrights.",
    "waterbirds": "Local research only. Retain CUB-200-2011 and Places original image terms. No redistribution permission assumed.",
    "cifar10": "Toronto CIFAR-10 research distribution. Retain attribution to Krizhevsky, Nair and Hinton. No redistribution permission assumed.",
}


def stage(task):
    root = Path("data") / task
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    archive = {}
    hashes = {}

    def copy(file, mapping, expected):
        path = Path("data/downloads") / file
        with path.open("rb") as f:
            md5 = hashlib.file_digest(f, "md5").hexdigest()
        size = path.stat().st_size
        if expected not in (md5, size):
            raise ValueError((file, md5, size))
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if sha != SHA256[file]:
            raise ValueError((file, sha))
        archive[file] = {"bytes": size, "sha256": sha, "md5": md5}
        pending = dict(mapping)
        with tarfile.open(path, "r:gz") as tar:
            for member in tar:
                name = member.name.removeprefix("./")
                if name not in pending:
                    continue
                target = pending.pop(name)
                dest = raw / target
                if (
                    not member.isfile()
                    or member.size > 40_000_000
                    or not dest.resolve().is_relative_to(raw.resolve())
                ):
                    raise ValueError(target)
                stream = tar.extractfile(member)
                assert stream
                data = stream.read()
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
                hashes[target] = hashlib.sha256(data).hexdigest()
        if pending:
            raise ValueError(list(pending)[:3])

    if task == "waterbirds":
        file = "waterbirds_v1.0.tar.gz"
        copy(file, {"metadata.csv": "metadata.csv"}, 489289072)
        with (raw / "metadata.csv").open() as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == "0"]
        assert len(rows) == len({r["place_filename"] for r in rows}) == 4795
        copy(file, {r["img_filename"]: r["img_filename"] for r in rows}, 489289072)
    elif task == "pets":
        txt = "annotations/trainval.txt"
        copy("annotations.tar.gz", {txt: txt}, "95a8c909bbe2e81eed6a22bccdf3f68f")
        files = [
            "images/" + line.split()[0] + ".jpg"
            for line in (raw / txt).read_text().splitlines()
            if line and not line.startswith("#")
        ]
        assert len(files) == 3680
        copy("images.tar.gz", {k: k for k in files}, "5c4f3ee8e5d25df40f4fd59a7f44e54c")
    elif task == "cifar10":
        copy(
            "cifar-10-binary.tar.gz",
            {
                f"cifar-10-batches-bin/data_batch_{i}.bin": f"data_batch_{i}.bin"
                for i in range(1, 6)
            },
            "c32a1d4ab5d03f1284b67883e8d87530",
        )
    else:
        raise ValueError(task)
    atomic(
        raw / "provenance.json",
        {
            "origin": URLS[task],
            "license": TERMS[task],
            "sha256": hashes,
            "archives": archive,
        },
    )
    prepare(root, task)
    atomic(
        Path(f"results/integration/{task}.json"),
        {
            "origin": URLS[task],
            "terms": TERMS[task],
            "archives": archive,
            "files": len(hashes),
        },
    )


if __name__ == "__main__":
    for task in sys.argv[1:]:
        if not (Path("data") / task / "train.json").exists():
            stage(task)
