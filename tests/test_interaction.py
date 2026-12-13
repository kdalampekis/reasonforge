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


def test_strict_threshold_and_distinct_seeds():
    from interaction_stats import HALF, diamond, gate

    values = {s: [HALF, -HALF] for s in range(8)}
    assert diamond(0, 0, 0, HALF)["large"] == 0
    for i in range(3):
        values[i] = [HALF + 1, -HALF - 1]
    assert not gate(values, set(values))["propose_B"]
    values[3] = [0, -HALF - 1]
    assert gate(values, set(values))["propose_B"]
    assert not gate(values, set(range(7)))["propose_B"]
    del values[7]
    assert not gate(values, set(range(8)))["propose_B"]


def test_counts_and_factorial_sign():
    from interaction_stats import HALF, diamond, factorial

    assert diamond(1, 0, 1, 1 + HALF + 1)["rescue"]
    assert diamond(HALF + 1, HALF + 1, HALF + 2, 0)["harm"]
    assert diamond(1, 2, 3, 4)["tie"]
    d = factorial(
        {
            "repeat_standard": 2,
            "new_standard": 7,
            "repeat_projected": 5,
            "new_projected": 6,
        }
    )
    assert d["D"] == d["repeat_effect"] - d["new_effect"]


def test_independent_gate_and_matched_hashes():
    from fractions import Fraction

    from interaction_plan import OUT
    from interaction_stats import rows
    from iteration_audit import read

    data = rows("scores")
    observed = set()
    for seed in range(201, 213):
        for arch in ("original", "deep"):
            s = {
                r["name"]: r
                for r in data
                if int(r["seed"]) == seed and r["arch"] == arch
            }
            assert len(s) == 14
            num = sum(
                int(s[k]["units"]) * m
                for k, m in [("Rxy", 1), ("R", 1), ("Rx", -1), ("Ry", -1)]
            )
            if abs(Fraction(num, 112 * 16 * 500)) > Fraction(1, 200):
                observed.add(seed)
            for arm in ("repeat", "new"):
                assert s[arm + "_projected"]["sha"] == s[arm + "_standard"]["sha"]
    result = read(OUT / "decision.json")
    assert sorted(observed) == result["qualifying"]
    assert result["propose_B"] == (len(observed) >= 4)
