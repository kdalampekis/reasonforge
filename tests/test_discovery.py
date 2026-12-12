import json
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from reasonforge.core import bits
from reasonforge.discovery.interactions import differences, shapley
from reasonforge.discovery.representation import (
    collision,
    expansions,
    margin,
    separator,
)
from reasonforge.discovery.scientist import PROBABILITY_TOOLS, Bridge, parse
from reasonforge.discovery.search import edits, explain, order
from reasonforge.probability import circuits as pc
from reasonforge.probability.learning import PairCircuit, train_probabilistic_circuit


def test_finite_duality():
    m = edits(4, 3)
    flipped = ((m & 3) == 3) | ((m & 4) > 0)
    keep, contrast = explain(m, flipped, 4)
    assert set(contrast) == {3, 4}
    assert keep in (5, 6)
    for i in range(4):
        if keep >> i & 1:
            assert np.any(flipped & ((m & (keep ^ (1 << i))) == 0))
    z = np.stack([~flipped, flipped], 1).astype(int)[None]
    with pytest.raises(ValueError):
        order("random", m, z, 4, 11, valid=np.ones((1, len(m))))
    assert m[order("formal", m, z, 4, 11)[0][0][0]] == 4


def test_geometry_exactness():
    x = bits(2)
    xor = x[:, 0] ^ x[:, 1]
    assert collision(x, xor) is None
    assert separator(x, xor)["status"] == "INFEASIBLE"
    assert separator(x[:, :1], xor)["collision"] == (0, 2)
    assert expansions(x, xor, xor[:, None])[-1]["status"] == "FEASIBLE"
    assert margin(x, x[:, 0], 1, 4)["status"] == "FEASIBLE"
    assert margin(x, x[:, 0], 1, 2)["status"] == "INFEASIBLE"


def test_coalition_indices():
    x = bits(3)
    a, b, c = x.T
    v = (a * b + 6 * a * b * c + 9 * c)[:, None]
    assert differences(v, (0, 1)) == 1 and differences(v, (0, 1, 2)) == 6
    assert shapley(v, 0, 1) == 4
    with pytest.raises(ValueError):
        differences(v, (0, 1), 2)


def test_decision_boundary():
    with pytest.raises(ValidationError):
        parse('{"action":"multi","hypothesis":"test","status":"PROVED"}', ["multi"])
    with pytest.raises(ValueError):
        parse('{"action":"run","hypothesis":"test"}', ["multi"])

    class Client:
        def complete(self, prompt, *, max_tokens):
            assert json.loads(prompt)["history"] == [] and max_tokens == 256
            return '{"action":"multi","hypothesis":"test"}'

    bridge = Bridge(
        "single",
        {"generalist": Client()},
        json.loads(Path("configs/scientist.json").read_text()),
    )
    for _ in range(6):
        assert bridge.ask("neural", "test", ["multi"], {}, [{"x": 1}]).action == "multi"
    with pytest.raises(RuntimeError):
        bridge.ask("neural", "test", ["multi"], {}, [])
    assert "compute_mpe" in PROBABILITY_TOOLS


def test_weighted_circuit_against_every_partial_assignment():
    from itertools import product

    rng = np.random.default_rng(8)
    counts = rng.integers(0, 5, 32).tolist()
    theory = pc.compile_sdd([v > 0 for v in counts])
    p = pc.learn_psdd(theory, counts)
    literals = [(Q(1, 3), Q(2, 3))] * 5
    assert pc.weighted_model_count(theory, literals) == sum(
        Q(2 ** i.bit_count(), 3**5) for i, c in enumerate(counts) if c
    )
    for evidence in product((-1, 0, 1), repeat=5):
        e = {k: b for k, b in enumerate(evidence) if b >= 0}
        pool = [
            i
            for i, c in enumerate(counts)
            if c and all((i >> k) & 1 == b for k, b in e.items())
        ]
        assert pc.reason_coverage(p, e) == Q(sum(counts[i] for i in pool), sum(counts))
        ans = pc.compute_mpe(p, e)
        if pool:
            assert (
                ans
                and ans[0] in pool
                and ans[1] == Q(max(counts[i] for i in pool), sum(counts))
            )
        else:
            assert ans is None


def test_bn_and_em():
    p = pc.bayes_network([((), [Q(1, 4)]), ((0,), [Q(1, 3), Q(1)])])
    assert p.mass == (Q(1, 2), 0, Q(1, 4), Q(1, 4))
    assert pc.compute_marginals(p, {1: 1}) == [Q(1, 2), 1]
    assert pc.compute_mpe(p, {0: 1, 1: 0}) is None
    with pytest.raises(ValueError):
        pc.compute_marginals(p, {0: 1, 1: 0})
    assert pc.em_step(p, [{0: 0}, {1: 1}]).mass[1] == 0
    with pytest.raises(ValueError):
        pc.repair_psdd(p, [1, 1, 0, 1])
    assert pc.probabilistic_counterexample(p, [0, 0, 1, 1], {0: 1}) == (3, Q(1, 4))
    assert pc.probabilistic_counterexample(p, [0] * 4, {}) is None


def test_sdp_and_risk():
    p = pc.learn_psdd(pc.compile_sdd([1] * 4), [97, 1, 1, 1])
    f = np.array([0, 1, 1, 1])
    assert pc.probabilistic_reason(p, f, 0, Q(95, 100))["fixed"] == []
    assert pc.probabilistic_reason(p, f, 0, Q(1))["fixed"] == [0, 1]
    assert pc.dependency_risk(p, f, np.arange(4) ^ 1) == Q(98, 100)


def test_discriminative_joint():
    x = torch.tensor(bits(3))
    net = PairCircuit(3)
    curve = train_probabilistic_circuit(net, x, x[:, 0], np.arange(8), 11, 25)
    assert curve[-1] < curve[0]
    assert torch.isclose(net(x).exp().sum(), torch.tensor(1.0))


def test_waterbird_reader_ignores_nontrain(tmp_path):
    from PIL import Image
    from prepare_rgb import prepare

    from reasonforge.core import digest

    raw = tmp_path / "raw"
    raw.mkdir()
    hashes = {}
    lines = ["img_filename,split,y,place", "absent.jpg,2,0,1", "also_absent.jpg,1,0,0"]
    for i in range(64):
        p = raw / f"{i}.png"
        Image.new("RGB", (40, 50), (i, 0, 0)).save(p)
        hashes[p.name] = digest(p.read_bytes())
        lines.append(f"{p.name},0,{i % 2},{i // 2 % 2}")
    path = raw / "metadata.csv"
    path.write_text("\n".join(lines))
    hashes[path.name] = digest(path.read_bytes())
    (raw / "provenance.json").write_text(
        json.dumps({"origin": "fixture", "license": "test", "sha256": hashes})
    )
    prepare(tmp_path, "waterbirds")
    assert len(np.load(tmp_path / "train.npz")["label"]) == 64


def test_large_exact_weights():
    model = pc.learn_psdd(
        pc.compile_sdd([1, 1]), np.array([2**62, 2**62], dtype=np.int64)
    )
    assert model.mass == (Q(1, 2), Q(1, 2))
    with pytest.raises(ValueError):
        pc.reason_coverage(model, {0.5: 1})
