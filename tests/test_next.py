import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch import nn

from reasonforge.core import digest
from reasonforge.data import world
from reasonforge.lab.bounds import bounded
from reasonforge.lab.constraints import incompatible
from reasonforge.lab.geometry import cosine, rank_limit, remove_conflict
from reasonforge.lab.operators import (
    REGISTRY,
    Budget,
    DeterministicPolicy,
    Laboratory,
    Operator,
    Proposal,
    Request,
    history,
    run,
)
from reasonforge.lab.patches import integer_scores, select
from reasonforge.training import checkpoint, network
from scripts.images import model


def test_patch_theorems():
    rng = np.random.default_rng(2)
    for _ in range(100):
        v = rng.integers(-100, 100, (8, 3))
        v[0] = [101, 0, 0]
        v[7] = [0, 101, 0]
        p = v.argmax(1)
        e = select(v, 0, 0, rng)
        s = e["verified"]
        assert all(p[i] == 1 for i in range(8) if i & s == s)
        assert all(
            any(p[i] != 1 for i in range(8) if i & m == m)
            for m in range(8)
            if m.bit_count() < s.bit_count()
        )
        assert p[e["contrast"]] != 0
        assert all(
            p[i] == 0 for i in range(8) if i.bit_count() < e["contrast"].bit_count()
        )


@pytest.mark.parametrize("kind", ["cnn", "mlp"])
def test_integer(kind):
    net = model(kind)
    x = torch.randint(0, 256, (5, 1, 32, 32)) / 255
    q = integer_scores(net, x)
    ref = copy.deepcopy(net).double()
    scale = 255
    with torch.no_grad():
        for m in ref:
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                for p in m.parameters():
                    p.copy_((p * 256).round() / 256)
                scale *= 256
            if isinstance(m, nn.AvgPool2d):
                scale *= 4
        out = ref((x * 255).double() / 255) * scale
    np.testing.assert_allclose(q, out.numpy(), rtol=1e-10, atol=1.0)
    assert np.array_equal(q.argmax(1), out.argmax(1).numpy())
    with pytest.raises(ValueError):
        integer_scores(nn.Sequential(nn.Sigmoid()), x)


def test_bounds_and_projection():
    layers = [
        (np.array([[256], [-256]]), np.array([-128, 128])),
        (np.array([[0, 0], [256, 0]]), np.zeros(2, int)),
    ]
    x = np.array([1])
    assert bounded(layers, x, (), 1)["status"] == "REFUTED"
    assert bounded(layers, x, (0,), 1)["status"] == "PROVED"
    assert bounded(layers, x, (), 1, 0)["status"] == "UNKNOWN"
    a = torch.tensor([1.0, 2.0])
    assert cosine(a, -a) == pytest.approx(-1)
    assert cosine(a, torch.zeros(2)) is None
    assert abs(float(remove_conflict(a, a) @ a)) < 1e-6
    assert torch.equal(remove_conflict(-a, a), -a)
    assert torch.linalg.matrix_rank(rank_limit(torch.eye(4), 2)) == 2
    assert len(incompatible(0, 1, np.array([1, 1]))) == 3


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = Path("artifacts/pilot_v1/D0_planted_11")
    p.mkdir(parents=True)
    d = world("D0")
    net = network(12, 11)
    with torch.no_grad():
        for w in net.parameters():
            w.zero_()
        net[0].weight[0, [0, 8]] = 1
        net[0].bias[0] = -1.5
        net[2].weight[0, 0] = 1
        net[4].weight[1, 0] = 1
    checkpoint(net, p / "I0.pt")
    j = int(
        np.flatnonzero(
            (d.split == "repair") & (d.X[:, 0] == 1) & (d.X[:, 8] == 1) & (d.y == 0)
        )[0]
    )
    (p / "evidence.json").write_text(json.dumps({"sample": j}))
    np.savez(
        p / "splits.npz",
        train=d.draw("train", 512, 0.99, 11),
        repair=np.flatnonzero(d.split == "repair"),
        iid=d.draw("dev", 256, 0.99, 1),
        independent=d.draw("dev", 256, -1, 2),
        reverse=d.draw("dev", 256, 0, 3),
    )
    hashes = {f.name: digest(f.read_bytes()) for f in p.iterdir()}
    (p / "done.json").write_text(
        json.dumps({"hashes": hashes, "rows": [{"model": hashes["I0.pt"]}]})
    )
    return tmp_path / "operators"


def test_roles(pilot):
    lab = Laboratory(pilot.parent, Budget())
    with pytest.raises(PermissionError):
        Operator("evaluator").invoke(lab, "train_candidate", "multi")
    with pytest.raises(PermissionError):
        Operator("pi").invoke(lab, "get_sealed")
    with pytest.raises(ValidationError):
        Request(tool="verify_property", status="PROVED")
    with pytest.raises(ValidationError):
        Proposal(methods=["multi", "multi"])
    with pytest.raises(RuntimeError):
        Operator("xai").invoke(lab, "predict")
    lab.start -= 1000
    with pytest.raises(TimeoutError):
        Operator("pi").invoke(lab, "inspect_model")


def test_mock(pilot):
    class Fake:
        def propose(self, history):
            return {"methods": ["hard"], "proof": "PROVED", "split": "final"}

    with pytest.raises(ValidationError):
        run(pilot, Budget(), Fake())
    with pytest.raises(RuntimeError, match="jobs exhausted"):
        run(pilot, Budget(jobs=1), DeterministicPolicy())
    with pytest.raises(RuntimeError, match="calls exhausted"):
        run(pilot, Budget(calls=2), DeterministicPolicy())
    assert not list(pilot.rglob("*.pt"))

    class Failed:
        def propose(self, history):
            raise ValueError("tool failure")

    with pytest.raises(ValueError):
        run(pilot, Budget(), Failed())
    assert not history(pilot).records


def test_operator_end_to_end(pilot):
    b = Budget(updates=2)
    result = run(pilot, b, DeterministicPolicy())
    assert len(result.evaluated) == 3
    assert run(pilot, b, DeterministicPolicy()) == result
    assert history(pilot).records == result.evaluated
    folder = next(pilot.glob("*/summary.json")).parent
    rows = [json.loads(l) for l in (folder / "events.jsonl").read_text().splitlines()]
    assert set(REGISTRY) <= {r["state"] for r in rows}
    assert (
        next(r for r in rows if r["state"] == "verify_property")["result"]["status"]
        == "PROVED"
    )
    (folder / "multi.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="tampered"):
        run(pilot, b, DeterministicPolicy())


def test_dual_condition_and_pareto():
    from fractions import Fraction

    from dual import validate
    from next_tables import pareto

    assert validate([[1], [-1]], [0, -1], [Fraction(1), Fraction(1)])
    assert not validate([[1], [-1]], [0, 1], [Fraction(1), Fraction(1)])
    assert not validate([[1], [1]], [-1, -1], [Fraction(1), Fraction(1)])
    assert pareto(np.array([[1, 2], [2, 1], [2, 2], [1, 2]])).tolist() == [
        True,
        True,
        False,
        True,
    ]
