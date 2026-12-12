import argparse
import json

from .core import Table, environment
from .data import fixture, world


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["fixture", "run"])
    p.add_argument("--config", type=argparse.FileType("r"))
    a = p.parse_args()
    if a.command == "run":
        from .experiment import Config, run

        if not a.config:
            p.error("--config required")
        run(Config.model_validate_json(a.config.read()))
        return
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
