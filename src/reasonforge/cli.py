import argparse
import json

from .core import Table, environment
from .data import fixture, world


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["fixture"])
    p.parse_args()
    d = world("D0")
    t = Table(d.X, fixture(d.X))
    print(
        json.dumps(
            {
                "environment": environment(),
                "D0": d.manifest(),
                "D1": world("D1").manifest(),
                "result": t.check(d.X[1792], (8, 9, 10), 1).model_dump(),
            }
        )
    )
