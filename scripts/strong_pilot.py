"""Disabled by default. Never loads .env files or forwards logs."""

import os
import time
from pathlib import Path

import torch
from scientist import read
from stress import CONDITIONS, run

from reasonforge.integration.provider import PaidChat
from reasonforge.memory import atomic, lock


def main():
    cfg = read("configs/strong_pilot.json")
    if not cfg["enabled"]:
        raise PermissionError("Model and budget approval required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/paid_v6")
    settings = read("configs/local_science.json")
    with lock(root):
        for condition in CONDITIONS:
            for arm in ("single", "team", "memory"):
                history: list = []
                for seed in settings["seeds"]:
                    name = f"{arm}/{condition}/{seed}"
                    out = root / name
                    file = out / "record.json"
                    if file.exists():
                        row = read(file)
                    else:
                        out.mkdir(parents=True)
                        start = time.monotonic()
                        client = PaidChat(
                            cfg,
                            root / "meter",
                            name,
                            settings["roles"],
                            lambda: os.environ["ADAPTION_API_KEY"],
                        )
                        row = run(seed, condition, arm, out, client, history)
                        if time.monotonic() - start > 195:
                            raise TimeoutError("episode timeout")
                        atomic(file, row)
                    history.append(
                        {
                            "tool": row["tool"],
                            "filter": row["check"],
                            "hits": row["hits"],
                            "selected": row["ranking"]["selected"],
                        }
                    )


if __name__ == "__main__":
    main()
