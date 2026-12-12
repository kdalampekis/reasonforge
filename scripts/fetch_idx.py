"""Fetch train files only from the MNIST mirror and Fashion-MNIST repository."""

import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np

SOURCES = {
    "mnist": (
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "f68b3c2dcbeaaa9fbdd348bbdeb94873",
        "d53e105ee54ea40749a09fcbcd1e9432",
    ),
    "fashion": (
        "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
        "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
        "25c81989df183df01b3e8a0aad5dffbe",
    ),
}


def read(name: str, download: bool = False) -> tuple[np.ndarray, np.ndarray]:
    url, *hashes = SOURCES[name]
    root = Path("data") / name
    root.mkdir(parents=True, exist_ok=True)
    out = []
    for suffix, md5, header in zip(
        ("images-idx3", "labels-idx1"), hashes, ((2051, 60000, 28, 28), (2049, 60000))
    ):
        path = root / f"train-{suffix}-ubyte.gz"
        if download and not path.exists():
            with urllib.request.urlopen(url + path.name, timeout=60) as response:
                blob = response.read()
        else:
            blob = path.read_bytes()
        if hashlib.md5(blob).hexdigest() != md5:
            raise ValueError(f"checksum {path}")
        raw = gzip.decompress(blob)
        if struct.unpack_from(">" + "I" * len(header), raw) != header:
            raise ValueError("IDX")
        out.append(
            np.frombuffer(raw, np.uint8, offset=len(header) * 4).reshape(header[1:])
        )
        if not path.exists():
            path.write_bytes(blob)
        print(path, hashlib.sha256(blob).hexdigest(), flush=True)
    return out[0], out[1]


if __name__ == "__main__":
    for dataset in SOURCES:
        read(dataset, True)
