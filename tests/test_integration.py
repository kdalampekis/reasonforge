from dataclasses import replace
from fractions import Fraction as Q

import numpy as np
import pytest
import torch
from debug_rgb import edit

from reasonforge.core import bits
from reasonforge.integration.audit import exhaust, validate
from reasonforge.integration.envelope import bounds, robust_reason
from reasonforge.integration.factors import select
from reasonforge.integration.geometry import extensions, information, lookup, near
from reasonforge.integration.inference import categorical_joint, marginalize, posterior
from reasonforge.integration.local import loopback
from reasonforge.probability import circuits as pc


def test_mixture():
    w = np.array([[0, 0, 1, 1], [3, 1, 0, 0], [1, 3, 1, 1]])
    e = np.array([1, 1, 0, 0], bool)
    good = np.array([1, 0, 1, 0], bool)
    vs, lo, hi = bounds(w, e, good)
    assert vs == [None, Q(3, 4), Q(1, 4)] and lo == Q(1, 4) and hi == Q(3, 4)
    assert bounds(w, ~np.ones(4, bool), good)[1:] == (None, None)
    assert robust_reason(w, good, good, 0)["fixed"] == [0]
    assert bounds((w[0] + 2 * w[1] + w[2])[None, :], e, good)[1] == Q(7, 12)


def test_closure_is_stronger_than_collision():
    h = np.array([[0], [1], [1], [2]])
    source = np.array([0, 0, 1, 1])
    required = {0: 0, 3: 1}
    assert lookup(h, source, required)["status"] == "INFEASIBLE"
    search = extensions(h, source, required, source[:, None])
    assert [s["status"] for s in search] == ["INFEASIBLE", "FEASIBLE"]
    assert search[-1]["pred"] == [0, 0, 1, 1]
    assert near(h, source)["distance"] == 0
    assert information(h, source, source)["IYX_Z"] == pytest.approx(0.5)


def test_support_audit():
    p = pc.learn_psdd(pc.compile_sdd([1, 0, 1, 1]), [1, 0, 1, 2])
    validate(p)
    with pytest.raises(ValueError):
        validate(replace(p, nodes=p.nodes[:-1] + ((0, 1, 1, Q(1, 2)),)))
    with pytest.raises(ValueError):
        validate(replace(p, mass=tuple(reversed(p.mass))))
    assert exhaust(3, 7)["evidence"] == 27


def test_masks_and_toggles():
    scores = np.array(
        [[0, 0.5, 1], [0, 0, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]
    )
    tie = np.array([0, 1, 2])
    used = np.zeros(3)
    assert select(scores, [1, 0, 0, 0, 0, 0], used, tie) == 2
    assert select(scores, [1, 0, 0, 1, 0, 0], used, tie, np.array([1, 1, 0], bool)) == 1
    with pytest.raises(ValueError):
        select(scores, [0] * 6, used, tie, np.ones(3, bool))


def test_completion():
    x = bits(3)
    joint = categorical_joint(x, x[:, 1], np.arange(8), 2)
    assert np.isclose(joint.sum(), 1)
    assert np.allclose(marginalize(x, joint, [0]), 0.5)
    assert np.allclose(marginalize(x, joint, [0, 1, 2]), posterior(joint))
    with pytest.raises(ValueError):
        posterior(np.zeros((2, 2)))


def test_rgb_border():
    x = torch.ones(16, 3, 32, 32)
    z = edit(x, torch.arange(16))
    assert (z[:, :, 3:-3, 3:-3] == 1).all() and (x == 1).all()
    assert len(torch.unique(z.flatten(1), dim=0)) == 16
    assert torch.all(z[15, :, :3] == 128 / 255)


def test_loopback_rejects_arbitrary_url():
    with pytest.raises(ValueError):
        loopback("https://example.invalid/")
