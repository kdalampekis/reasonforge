"""No model access. Run separately from historical test suites."""

import numpy as np
import pytest
from core import Meter, load, pad, parse, verify
from diagnostics import chance, prefix
from extension import certify, render
from formal import minima
from PIL import Image
from tables import distance, reconstruct


def test_proper_subsets():
    assert minima([1, 7, 11, 12]) == [1, 12]
    for r in load("formal"):
        assert r["minimal"] == [
            i for i in r["hits"] if all(j == i or j | i != i for j in r["hits"])
        ]


def test_transform():
    im = Image.fromarray(
        np.random.default_rng(1).integers(0, 255, (80, 70, 3), dtype=np.uint8)
    )
    for m in range(16):
        a = pad(im, m)
        assert verify(im, a, m) and a.tobytes() == reconstruct(im, m).tobytes()
        a.putpixel((20, 20), (255, 255, 255))
        assert not verify(im, a, m)
    for m in range(20):
        assert certify(im, render(im, m, 0), m) == (
            "transport" if m < 8 else "synthetic" if m < 16 else "UNKNOWN"
        )


def test_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr("core.O", tmp_path)
    meter = Meter("test", 1)
    with pytest.raises(ZeroDivisionError):
        meter.call("failed", lambda: 1 / 0)
    with pytest.raises(RuntimeError, match="cap"):
        Meter("test", 1).call("another", dict)


def test_field():
    assert parse(["Subtotal 10,000", "TOTAL", "13.000"])[0] == "13000"
    assert parse(["Subtotal 7"])[0] == ""
    assert distance("549", "594") == 2


def test_probability():
    assert chance(15, 3, 1) == pytest.approx(0.2)
    assert prefix([3], 4) == 0
    assert prefix([3], 5) == pytest.approx(1 / 6)
    assert prefix([4], 4) == 1
    assert prefix([], 15) == 0


def test_accounts():
    for name, cap in [
        ("screen", 256),
        ("speech", 256),
        ("tables", 1000),
        ("extension", 2000),
    ]:
        z = Meter(name, cap)
        assert z.count == len(z.rows) <= cap
    assert all(len(set(v["order"]["uniform"])) == 15 for v in load("formal"))
