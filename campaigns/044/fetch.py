"""Explicit public train objects only. No account or dataset code."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("data/044")


def fetch(index):
    audio = index != "cord"
    if audio:
        assert index in ("0", "10", "20", "30")
        prefix = "data/train/train-" + index.zfill(5)
        name = "audio" + index
        rev = "278418261b4161f6603e06431fa05f9416aaee99"
        repo = "pollen-robotics/speech-commands-v0.02"
        folder = "data/train"
    else:
        prefix = "data/train-00000"
        name = "cord0"
        rev = "7f0115a4b758a71d6473b8d085751692da2fef98"
        repo = "naver-clova-ix/cord-v2"
        folder = "data"
    ROOT.mkdir(parents=True, exist_ok=True)
    meta = ROOT / ("audio-list.json" if audio else "cord-list.json")

    def get(url, dest, cap):
        subprocess.run(
            [
                "curl",
                "-q",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                "--max-time",
                "450",
                "--max-filesize",
                str(cap),
                url,
                "-o",
                str(dest),
            ],
            check=True,
        )

    if not meta.exists():
        get(
            f"https://huggingface.co/api/datasets/{repo}/tree/{rev}/{folder}",
            meta,
            500000,
        )
    (row,) = [r for r in json.loads(meta.read_text()) if r["path"].startswith(prefix)]
    path = ROOT / (name + ".parquet")
    assert row["size"] < 520000000
    if not path.exists():
        get(
            f"https://huggingface.co/datasets/{repo}/resolve/{rev}/" + row["path"],
            path,
            row["size"],
        )
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == row["lfs"]["oid"]
    print(name, row["size"], row["lfs"]["oid"], flush=True)


if __name__ == "__main__":
    for i in sys.argv[1:]:
        fetch(i)
