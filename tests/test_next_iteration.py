import json

import numpy as np
import pytest
import torch
from context_shift import features
from stress import protocol, support_case
from value_study import choices, priors
from vision_probe import arms, measure, risk
from vision_train import model

from reasonforge.integration.provider import PaidChat, ProviderFailure


def test_proper_subsets_not_minimum_length():
    z = np.array([[1, 0] if not (j & 1 or j & 6 == 6) else [0, 1] for j in range(8)])
    keep, minimal, _ = choices(np.arange(8), z, np.zeros((6, 8)))
    assert set(minimal) == {1, 6} and keep & 1 and keep & 6
    assert keep.bit_count() == 2


def test_probability_and_hidden_support():
    raw, e = priors()
    assert sum(raw) == 60 and int(e["count"]) == 18
    assert support_case(11)[1] == "reject"
    assert support_case(23)[1] == "accept"
    assert support_case(11)[0]["estimated_error"] == "0"


def test_common_shuffle_and_distractor():
    a = protocol(11, "shuffle")
    assert a == protocol(11, "synonym") == protocol(11, "lean")
    b = protocol(11, "distractor")
    assert a[:2] == b[:2] and [x for x in b[2] if x != "continued"] == a[2]


def test_loo_risk_and_replay_weights():
    y = np.array([0, 0, 1, 1, 1])
    c = np.array([0, 0, 0, 1, 1])
    s = np.zeros(5, bool)
    r = risk(y, c, s, np.array([1, 0, 0, 1, 1], bool))
    assert np.allclose(r, [1 / 3, 2 / 3, 1 / 2, 2 / 3, 2 / 3])
    d = {"cluster": c, "risk": r, "loss": r, "count": r, "outer": r}
    for name, p in arms(y, d).items():
        if p is not None:
            assert np.isclose(p.sum(), 1)
            if name != "cluster":
                assert np.isclose(p[y == 1].sum(), 0.5)


def test_disjoint_pixel_views():
    x = torch.zeros(3, 3, 32, 32)
    x[1, :, 15, 15] = 1
    x[2, :, 0, 0] = 1
    f = features(x)
    assert np.array_equal(f["outer"][0], f["outer"][1])
    assert np.array_equal(f["center"][0], f["center"][2])
    assert not np.array_equal(f["outer"][0], f["outer"][2])


def test_mask_certificates():
    torch.manual_seed(8)
    net = model("pets").eval()
    x = torch.rand(6, 3, 32, 32)
    y = np.array([0, 0, 0, 1, 1, 1])
    data = measure(net, x, y, net[:-1](x).detach(), 9)
    for codes, k in zip(data["codes"], data["keep"]):
        assert all(codes[m] == codes[0] for m in range(16) if not (m & k))
    assert (y[data["donor"]] == y).all()


PROMPT = json.dumps({"choices": ["yes", "no"], "role": "generalist"})
CONFIG = {
    "enabled": True,
    "approved_model": "fixture",
    "approved_host": "example.invalid",
    "approved_usd": 0.1,
}


def transport(tmp_path, send, cfg=CONFIG):
    return PaidChat(
        cfg,
        tmp_path,
        "single/plain/11",
        {"generalist": "choose"},
        lambda: "fixture-only",
        send,
    )


def test_default_deny(tmp_path):
    with pytest.raises(PermissionError):
        transport(tmp_path, None, {"enabled": False})
    assert not list(tmp_path.iterdir())


def test_reservation_across_restarts(tmp_path):
    def mock(host, body, credential):
        assert host == "example.invalid" and credential.encode() not in body
        return {
            "usage": {
                "prompt_tokens": 200,
                "completion_tokens": 8,
                "total_tokens": 208,
            },
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"action":"yes","hypothesis":"test"}'},
                }
            ],
        }

    for _ in range(2):
        assert "yes" in transport(tmp_path, mock).complete(PROMPT, max_tokens=96)
    with pytest.raises(ProviderFailure):
        transport(tmp_path, mock).complete(PROMPT, max_tokens=96)
    assert "fixture-only" not in (tmp_path / "reservations.json").read_text()


def test_failed_request_halts_without_echo(tmp_path):
    def fail(host, body, credential):
        raise OSError(credential)

    with pytest.raises(ProviderFailure) as error:
        transport(tmp_path, fail).complete(PROMPT, max_tokens=96)
    assert "fixture-only" not in str(error.value)
    with pytest.raises(ProviderFailure, match="halted"):
        transport(tmp_path, fail).complete(PROMPT, max_tokens=96)
