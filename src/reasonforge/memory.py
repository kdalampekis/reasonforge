import fcntl
import json
import os
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def lock(root: Path) -> Iterator[None]:
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def atomic(path: Path, obj: object) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False))
    os.replace(tmp, path)


def event(root: Path, run: str, state: str, **info: object) -> None:
    row = json.dumps(
        {"time": time.time(), "run": run, "state": state, **info}, allow_nan=False
    )
    with sqlite3.connect(root / "memory.db") as db:
        db.execute(
            "create table if not exists ledger(run text,state text,payload text)"
        )
        db.execute("insert into ledger values(?,?,?)", (run, state, row))
    with (root / "events.jsonl").open("a") as f:
        f.write(row + "\n")
