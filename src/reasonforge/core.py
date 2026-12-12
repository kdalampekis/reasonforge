import hashlib
import json
import platform
import sys
import time
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict


def digest(x: object) -> str:
    b = (
        x
        if isinstance(x, bytes)
        else json.dumps(x, sort_keys=True, separators=(",", ":")).encode()
    )
    return hashlib.sha256(b).hexdigest()


def array_id(a: np.ndarray) -> str:
    return digest(str((a.dtype, a.shape)).encode() + a.tobytes())


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    schema_version: Literal[1] = 1


class Result(Record):
    status: Literal["PROVED", "REFUTED", "UNKNOWN", "ERROR"]
    query: str
    backend: str
    seconds: float
    witness: tuple[int, ...] | None = None
    detail: str = ""


def environment() -> dict:
    import torch
    import z3

    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "z3": z3.get_version_string(),
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "device": "cpu",
    }


def bits(n: int) -> np.ndarray:
    if not 0 <= n <= 16:
        raise ValueError("enumeration cap")
    return (np.arange(1 << n)[:, None] >> np.arange(n) & 1).astype(np.int64)


class Table:
    """Explicit binary relation, integer labels. Verification is relative to these rows."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        if (
            X.ndim != 2
            or not 0 < len(X) <= 65536
            or y.shape != (len(X),)
            or not np.isin(X, [0, 1]).all()
            or not np.isin(y, [0, 1]).all()
        ):
            raise ValueError("invalid domain")
        self.X, self.y = X.astype(int), y.astype(int)
        self.index = {row.tobytes(): i for i, row in enumerate(self.X)}
        if len(self.index) != len(X):
            raise ValueError("duplicate assignment")
        self.X.flags.writeable = self.y.flags.writeable = False
        self.id = digest([array_id(self.X), array_id(self.y), "identity/first"])
        self.calls: list[Result] = []

    def check(self, x: np.ndarray, S: tuple[int, ...], c: int) -> Result:
        start = time.perf_counter()
        if (
            x.shape != (self.X.shape[1],)
            or not np.isin(x, [0, 1]).all()
            or x.astype(int).tobytes() not in self.index
            or c not in (0, 1)
            or any(i < 0 or i >= len(x) for i in S)
        ):
            raise ValueError("invalid query")
        q = digest([self.id, x.tolist(), S, c])
        match = self.y != c
        for i in S:
            match &= self.X[:, i] == x[i]
        w = None
        if match.any():
            z = self.X[match.argmax()]
            assert self.y[self.index[z.tobytes()]] != c and all(z[i] == x[i] for i in S)
            w = tuple(z.tolist())
        r = Result(
            status="REFUTED" if w is not None else "PROVED",
            query=q,
            backend="finite-v1",
            seconds=time.perf_counter() - start,
            witness=w,
            detail=str(len(self.X)),
        )
        self.calls.append(r)
        return r
