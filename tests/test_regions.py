from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from transfer import admissions

from reasonforge.core import bits, digest
from reasonforge.data import truth
from reasonforge.regions.bench import Mock, Task, choose, frontier
from reasonforge.regions.cube import interaction, regions
from reasonforge.regions.feasibility import propagate, replay, validate_hull
from reasonforge.regions.repair import construct
from reasonforge.regions.rgb import Manifest, load_rgb, rgb_model
from reasonforge.solver import exact
from reasonforge.training import network, quantize


def test_conditional_region():
    q = np.zeros((8, 1, 2), int)
    q[np.arange(8), 0, np.arange(8) % 2] = 2
    r = {"failure": 7, "verified": 1, "contrast": 1}
    masks = regions(q, [(0, r)], np.array([0]), 11)
    assert masks["mean"].tolist() == [[False, True] * 4]
    assert masks["approx"].equal(masks["mean"])
    for invalid in (2, 3, 7):
        with pytest.raises(ValueError):
            regions(q, [(0, {**r, "verified": invalid})], np.array([0]), 11)
    a = torch.Tensor(bits(3))
    assert interaction(a[None]) == 0
    assert interaction((a[:, 0] * a[:, 1]).view(1, 8, 1)) > 0


def test_exact_forcing_and_rejection():
    h = np.array([[0], [2], [0], [2]])
    # First two rows fixed, last two belong to one free invariant group.
    groups = np.array([[0, 0], [1, 1], [2, 3]])
    req = {0: 0, 1: 1}
    events = propagate(h, req, groups)
    assert len(events) == 2 and replay(h, req, groups, events) == "INFEASIBLE"
    assert replay(h, req, groups, events[:1]) == "UNKNOWN"
    events[-1]["proof"]["weights"][0] = "-1"
    with pytest.raises(ValueError):
        replay(h, req, groups, events)
    assert not validate_hull(h, req, {"rows": [0, 1], "weights": ["1", "1"]})


@pytest.mark.parametrize("arm", ["skip", "formula"])
def test_constructive_oracle(arm):
    net = network(12, 17)
    before = quantize(net)
    child = construct(SimpleNamespace(parent=net), arm, [])
    X = bits(12)
    assert np.array_equal(exact(X, quantize(child)).argmax(1), truth(X))
    assert np.array_equal(exact(X, before), exact(X, quantize(net)))


def test_benchmark_forgery():
    t = Task(
        name="AG4", role="verifier", choices=("retry", "abstain"), evidence=((1,),)
    )
    assert choose(Mock("team"), t) == "abstain"
    for action, error in [
        ({"action": "abstain", "status": "PROVED"}, ValidationError),
        ({"action": "train"}, ValueError),
    ]:
        with pytest.raises(error):
            choose(SimpleNamespace(decide=lambda _, a=action: a), t)
    assert frontier([(1, 0.1), (2, 0.2), (1, 0.2), (2, 0.2)]) == [0, 1, 3]


def test_tabular_pairs():
    d = admissions()
    for j in (256, 512):
        assert np.array_equal(d.y, d.y[np.arange(len(d.y)) ^ j])
        assert np.array_equal(d.split, d.split[np.arange(len(d.y)) ^ j])


def test_rgb_contract(tmp_path):
    p = tmp_path / "train.npz"
    x = np.random.default_rng(11).integers(256, size=(64, 32, 32, 3), dtype=np.uint8)

    def make():
        np.savez(
            p,
            rgb=x,
            label=np.arange(64) % 2,
            source=np.arange(64),
            group=(np.arange(64) // 2) % 2,
        )
        return Manifest(
            dataset="waterbirds",
            split="train",
            origin="synthetic",
            license="fixture",
            sha256=digest(p.read_bytes()),
        )

    meta = make()
    data, _, ids, _ = load_rgb(p, meta)
    assert len(np.unique(np.concatenate(ids))) == 64
    assert rgb_model(2)(data[:3]).shape == (3, 2)
    x[0] = x[1]
    new = make()
    with pytest.raises(ValueError):
        load_rgb(p, meta)
    with pytest.raises(ValueError):
        load_rgb(p, new)
    with pytest.raises(ValidationError):
        Manifest.model_validate({**meta.model_dump(), "split": "test"})


def test_fractional_features_cannot_be_truncated():
    assert not validate_hull(
        np.array([[0.1], [0.9]]), {0: 0, 1: 1}, {"rows": [0, 1], "weights": ["1", "1"]}
    )
