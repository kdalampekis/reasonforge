import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch
from adaptation import design
from adaptive_pilot import main, plan
from blind_panel import conditional, transform
from depth_boolean import sums
from minimality import dual

from reasonforge.integration.provider import SNAPSHOTS, PaidChat, ProviderFailure


def test_all_three_bit_duals():
    ids = np.arange(8)
    for flip in product([False, True], repeat=7):
        changed = np.array((False, *flip))
        m, r = dual(changed)
        assert set(m) == {
            j for j in ids if changed[j] and changed[(ids & j) == ids].sum() == 1
        }
        valid = np.array([not changed[ids & k == 0].any() for k in ids])
        assert set(r) == {
            j for j in ids if valid[j] and valid[(ids & j) == ids].sum() == 1
        }
        assert all(i & j for i in m for j in r)
    with pytest.raises(ValueError):
        dual(np.ones(4, bool))


def test_mass_transform():
    raw = np.arange(64).reshape(4, 16)
    assert np.array_equal(
        sums(raw),
        np.stack([raw[:, np.arange(16) & r == 0].sum(1) for r in range(16)], 1),
    )


def test_unseen_cell_and_no_label_leak():
    flags = np.zeros((512, 8), bool)
    flags[256:, 2] = True
    wrong = np.zeros(512, bool)
    v = conditional(flags, wrong)
    wrong[256:] = True
    assert np.array_equal(conditional(flags, wrong), v)
    assert v[0] == 1 / 258 and v[-1] == 0.5


def test_intervention_order():
    x = torch.ones(2, 3, 32, 32)
    m = torch.zeros(2, 1, 32, 32, dtype=torch.bool)
    m[:, :, :16, :16] = True
    assert torch.all(transform(x, m, 3) == 0.5)
    assert torch.all(transform(x, m, 3 + 64) == 0.325)
    assert torch.equal(transform(x, m, 0), x)


def test_independent_presentation():
    for s in (11, 23, 37, 53, 71):
        tools, methods = design(s, "000")
        assert design(s, "100")[0] != tools and design(s, "100")[1] == methods
        assert design(s, "010")[0] == tools and design(s, "010")[1] != methods
        assert design(s, "111") == design(s, "110")


def test_campaign_ceiling():
    cfg = json.loads(Path("configs/adaptive_pilot.json").read_text())
    for stage, expected in [("smoke", 3248640), ("comparison", 13536000)]:
        jobs, prices = plan(cfg, stage)
        assert 9 * len(jobs) * len(prices) in (108, 450)
        assert sum(prices.values()) == expected
        with pytest.raises(PermissionError):
            main(stage)
    cfg["comparison"]["cap_usd"] = 10
    with pytest.raises(ValueError):
        plan(cfg, "comparison")


@pytest.mark.parametrize("model", list(SNAPSHOTS))
def test_snapshot_accounting(tmp_path, model):
    def fake(host, body, key):
        p = json.loads(body)
        assert host == "api.openai.com"
        assert p["max_completion_tokens"] == SNAPSHOTS[model][2]
        if model.startswith("gpt-5"):
            assert p["reasoning_effort"] == "low" and "temperature" not in p
        return {
            "model": model,
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"action":"a","hypothesis":"test"}'},
                }
            ],
        }

    i, o, t = SNAPSHOTS[model]
    reserve = 4096 * i + o * t
    cfg = {
        "approved_model": model,
        "approved_host": "api.openai.com",
        "approved_usd": reserve / 1e6,
        "enabled": True,
    }
    client = PaidChat(
        cfg, tmp_path, "team/100/11", {"domain": "choose"}, lambda: "fixture-only", fake
    )
    prompt = json.dumps({"role": "domain", "choices": ["a"]})
    client.complete(prompt, max_tokens=96)
    with pytest.raises(ProviderFailure):
        client.complete(prompt, max_tokens=96)
    assert (
        json.loads((tmp_path / "reservations.json").read_text())[0][
            "reserved_micro_usd"
        ]
        == reserve
    )
