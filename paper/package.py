"""Create and test a deterministic distribution from the frozen replay directory."""

import hashlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

paper = Path(__file__).resolve().parent
files = paper / "reproduction"
names = [
    "README.md",
    "requirements.txt",
    "protocol.md",
    "origins.json",
    "parents.npz",
    "anchors.csv",
    "family.csv",
    "reported.csv",
    "replay.py",
    "audit.csv",
    "sizes.csv",
    "seeds.csv",
    "statistics.csv",
]


def checks(root):
    return "".join(
        f"{hashlib.sha256((root / n).read_bytes()).hexdigest()}  {n}\n" for n in names
    )


(files / "SHA256SUMS").write_text(checks(files))
target = paper / "reproduction.zip"
with ZipFile(target, "w") as z:
    for name in names + ["SHA256SUMS"]:
        z.writestr(
            ZipInfo(name), (files / name).read_bytes(), compress_type=ZIP_DEFLATED
        )
with TemporaryDirectory() as d:
    root = Path(d)
    with ZipFile(target) as z:
        z.extractall(root)
    manifest = (root / "SHA256SUMS").read_text()
    assert checks(root) == manifest
    for output in ("audit", "sizes", "seeds", "statistics"):
        (root / f"{output}.csv").unlink()
    command = [sys.executable, "-I", "replay.py"]
    subprocess.run(command, cwd=root, check=True)
    assert checks(root) == manifest
    # A corrupted recorded draw must fail, even with the same aggregate hit counts.
    path = root / "anchors.csv"
    path.write_text(path.read_text().replace(",10692,0,2892,", ",10693,0,2892,", 1))
    result = subprocess.run(command, cwd=root, check=False, capture_output=True)
    assert result.returncode and b"AssertionError" in result.stderr
    print("Isolated regeneration, integrity and corruption checks passed.")
print(hashlib.sha256(target.read_bytes()).hexdigest(), target.name)
