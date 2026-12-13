import numpy as np
import torch
from interaction_fit import project
from interaction_plan import jobs, replay, sample


def test_simultaneous_projection_preserves_norm_and_other_rows():
    a = torch.tensor([[2.0, 0.0], [-1.0, 1.0], [0.0, 2.0]], dtype=torch.float64)
    raw, out, active, zero = project(a, 0, 1)
    # Removing each negative component simultaneously yields (1,1),(0,1),(0,2).
    expected = torch.tensor([1.0, 4.0], dtype=a.dtype)
    assert active and not zero
    assert torch.allclose(out, expected * raw.norm() / expected.norm())
    assert torch.equal(project(a, 1, 2)[1], raw)
    assert torch.equal(project(a, 1, 0)[1], out)


def test_zero_and_antiparallel():
    for a in (torch.zeros(2, 2), torch.tensor([[1.0, 0.0], [-2.0, 0.0]])):
        raw, out, active, zero = project(a, 0, 1)
        assert zero and not active and torch.equal(raw, out)


def test_replay_and_missing_support():
    c = np.array([[i, i ^ 1024, 1] for i in range(8)] + [[0, 2048, 1]])
    for k, n in [(7, 0), (8, 5), (9, 9)]:
        p = sample(c[:k], 201, 0)
        replay(p)
        assert len(jobs(p)) == n
        if k == 9:
            sets = jobs(p)
            a, b = [sets[t + "_standard"] for t in ("new", "repeat")]
            assert len(set(a) & set(b)) == 7
            assert len(set(c[a, 0])) == len(set(c[b, 0])) + 1
