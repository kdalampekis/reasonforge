import subprocess
import sys
from pathlib import Path

subprocess.run(
    [
        "clang++",
        "-std=c++17",
        "-O3",
        "-ffp-contract=off",
        "-Wall",
        "-Werror",
        "-dynamiclib",
        "campaigns/046/cold.cpp",
        "-o",
        str(Path(sys.argv[1]) / "cold.dylib"),
    ],
    check=True,
)
