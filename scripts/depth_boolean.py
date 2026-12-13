from pathlib import Path

import iteration_audit
import numpy as np
import torch
from iteration_audit import read, save
from minimality import source
from value_study import priors
from vision_train import SEEDS

from reasonforge.core import bits, digest
from reasonforge.data import world
from reasonforge.memory import atomic
from reasonforge.solver import exact
from reasonforge.training import quantize

ROOT = Path("results/depth")


def sums(weights):
    # At mask r the free bits are the complement of r.
    v = weights.copy()
    n = v.shape[-1]
    if not n or n & (n - 1):
        raise ValueError("dimension")
    for i in range(n.bit_length() - 1):
        k = 1 << i
        t = v.reshape(-1, 2, k)
        t[:, 1] += t[:, 0]
    return v[..., ::-1]


def census(j, p, y, w):
    idx = np.arange(len(p))
    order = idx ^ j
    values = np.stack([w, w * (p == p[j]), w * (y == y[j])])
    mass, decision, label = sums(values[:, :, order].copy())
    retained = decision * 20 >= mass * 19
    truthful = label * 20 >= mass * 19
    admissible = (mass > 0).any(0)
    result = {}
    for name, ok in [
        ("logical", decision[1] == mass[1]),
        ("bayes", retained[0]),
        ("robust", retained.all(0)),
        ("joint", (retained & truthful).all(0)),
    ]:
        r = min(map(int, np.flatnonzero(ok & admissible)), key=int.bit_count)
        keep = ((idx ^ j) & r) == 0
        a, b, c = values[:, :, keep].sum(2)
        assert np.array_equal(
            np.stack([a, b, c]), np.stack([mass[:, r], decision[:, r], label[:, r]])
        )
        result[name] = {
            "mask": r,
            "size": r.bit_count(),
            "mass": a.tolist(),
            "decision": b.tolist(),
            "label": c.tolist(),
            "worst_decision": float(min(b[a > 0] / a[a > 0])),
            "worst_truth": float(min(c[a > 0] / a[a > 0])),
            "unsupported": int((a == 0).sum()),
        }
    return result


def audit():
    torch.set_num_threads(1)
    raw = bits(14)
    idx = np.arange(len(raw))
    y = ((idx & 3) == 3) | ((idx & 12) == 12)
    split = world("D0").split[idx % 256]
    dev = split == "dev"
    e1 = (raw[:, 8:11].sum(1) >= 2) != y
    e2 = (raw[:, 11:].sum(1) >= 2) != y
    code = e1.astype(int) + 2 * e2 + 4 * raw[:, 7]
    w = np.stack(
        [
            priors()[0][code],
            np.ones(len(y), int),
            1 + 20 * (e1 & e2),
            (e1 & e2).astype(int),
        ]
    )
    summary = []
    discoveries = []
    certificates = []
    repairs = []
    fibers = []
    for arch in ("original", "deep"):
        for seed in SEEDS:
            base = {"arch": arch, "seed": seed}
            root = Path(f"artifacts/minimal_v7/{arch}_{seed}")
            data = read(root / "done.json")
            a, net, sha = source(seed, arch)
            x = raw[:, a["perm"]]
            assert data["parent"] == sha
            z = exact(x, quantize(net))
            p = z.argmax(1)
            decode = raw[:, np.argsort(a["perm"])] @ (1 << np.arange(14))
            sizes = raw.sum(1)
            attempts = covered = allhits = 0
            hitsets: dict = {}
            for i, row in enumerate(data["cert"]):
                j = row["source"]
                assert p[j] == y[j] and split[j] == "repair"
                ids = decode ^ j
                bad = p[ids] != p[j]
                # Full upward closures reconstructed directly from the recorded antichains.
                upward = np.zeros(len(idx), bool)
                for m in row["minima"]:
                    assert bad[m] and bad[(idx & m) == idx].sum() == 1
                    upward |= (idx & m) == m
                assert np.all(upward[bad])
                sufficient = np.zeros(len(idx), bool)
                for r in row["reasons"]:
                    assert not bad[(idx & r) == 0].any()
                    sufficient |= (idx & r) == r
                assert np.array_equal(sufficient, ~upward[::-1])
                assert all(
                    not sufficient[r ^ (1 << t)]
                    for r in row["reasons"]
                    for t in range(14)
                    if r >> t & 1
                )
                local = [m for m in row["minima"] if m.bit_count() <= 3]
                attempts += min(4, len(local))
                covered += any((ids[m] ^ j) & 255 == 0 for m in local)
                allhits += sum((int(ids[m]) ^ j) & 255 == 0 for m in local)
                c = census(j, p, y, w)
                assert (
                    min(int(v).bit_count() for v in row["reasons"])
                    == c["logical"]["size"]
                )
                certificates.append(
                    {
                        **base,
                        "source": j,
                        "reasons": row["reasons"],
                        "flips": row["minima"],
                        "criteria": c,
                    }
                )
                for name, v in c.items():
                    summary.append(
                        {
                            **base,
                            "source": j,
                            "criterion": name,
                            **{
                                key: v[key]
                                for key in (
                                    "size",
                                    "mask",
                                    "worst_decision",
                                    "worst_truth",
                                    "unsupported",
                                )
                            },
                        }
                    )
                for name, events in data["events"].items():
                    e = events[i]
                    m = e["mask"]
                    assert ids[m] == e["target"] and e["valid"] == (
                        ids[m] % 256 == j % 256
                    )
                    assert e["flip"] == bad[m] and e["truth"] == (y[ids[m]] == y[j])
                    if name == "shortest":
                        assert sizes[m] == sizes[bad].min()
                    if name.startswith("l0_"):
                        legal = (sizes > 0) & (sizes <= int(name[-1]))
                        score = z[ids, int(not y[j])] - z[ids, int(y[j])]
                        assert score[legal].max() == score[m]
                    discoveries.append(
                        {
                            **base,
                            "method": name,
                            **e,
                            "size": int(sizes[m]),
                            "hit": int(e["valid"] and e["flip"]),
                            "matched_integral": row["matched_expectation"]
                            if name == "matched"
                            else None,
                        }
                    )
            for row in data["rows"]:
                name = row["method"]
                examples = row["ids"]
                assert examples == hitsets.setdefault(name, examples)
                assert all(p[j] != y[j] and split[j] == "repair" for j in examples)
                if name in data["events"]:
                    assert examples == [
                        e["target"]
                        for e in data["events"][name]
                        if e["valid"] and e["flip"]
                    ]
                net.load_state_dict(
                    torch.load(
                        root / f"{name}_{row['objective']}.pt", weights_only=True
                    )
                )
                q = exact(x, quantize(net)).argmax(1)
                for key, mask in [("shift", dev & e1 & e2), ("iid", dev & ~e1 & ~e2)]:
                    assert row[key] == (q[mask] == y[mask]).mean()
                assert row["fixed"] == (q[examples] == y[examples]).sum()
                assert row["retained"] == sum(
                    (q[((idx ^ j) & r) == 0] == p[j]).all() for j, r in data["rules"]
                )
                repairs.append(
                    {
                        **base,
                        **{k: v for k, v in row.items() if k not in ("ids", "curve")},
                        "examples": len(examples),
                        "set_hash": digest(examples),
                        "sources": len({j % 256 for j in examples}),
                        "attempts": attempts
                        if name in ("alternatives", "first4", "likely4", "margin4")
                        else (0 if name == "continued" else 16),
                        "attainable": covered,
                        "all_valid_minima": allhits,
                        "parent_shift": float(
                            (p[dev & e1 & e2] == y[dev & e1 & e2]).mean()
                        ),
                    }
                )
            transfer = (
                data["transfer"]
                if arch == "original"
                else read(f"artifacts/value_v6/{seed}/done.json")["transfer"]
            )
            tests = [
                e1 & ~e2,
                ~e1 & e2,
                e1 == (raw[:, 6] != y),
                raw[:, 8:].sum(1) % 2 != y,
            ]
            for row in transfer["results"]:
                file = (
                    root / "fibers"
                    if arch == "original"
                    else Path(f"artifacts/value_v6/{seed}")
                )
                net.load_state_dict(
                    torch.load(file / (row["arm"] + ".pt"), weights_only=True)
                )
                q = exact(x, quantize(net)).argmax(1)
                assert row["unseen"] == [
                    float((q[dev & t] == y[dev & t]).mean()) for t in tests
                ]
                fibers.append(
                    {**base, **{k: row[k] for k in ("arm", "worst", "aligned", "lost")}}
                )
            print(arch, seed, flush=True)
    iteration_audit.OUT = ROOT
    for name, rows in [
        ("criteria", summary),
        ("discoveries", discoveries),
        ("repairs", repairs),
        ("fibers", fibers),
    ]:
        save(name, rows)
    atomic(ROOT / "certificates.json", certificates)


if __name__ == "__main__":
    audit()
