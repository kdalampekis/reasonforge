"""Fresh replay on every v2 candidate and conditional patch reason."""

import json
from pathlib import Path

import numpy as np
import torch
from fetch_idx import read
from forensics import independent, load
from geometry_study import load_case
from images import model, paint, scores

from reasonforge.core import Table, digest
from reasonforge.lab.operators import checked_summary
from reasonforge.lab.patches import integer_scores
from reasonforge.p3.changes import partition
from reasonforge.p3.domain import dependence, mutable
from reasonforge.solver import exact
from reasonforge.training import quantize

A = Path("artifacts")


def geometry() -> None:
    for file in sorted((A / "geometry_v2").glob("*/done.json")):
        case = load_case(int(file.parent.name))
        d = case.d
        for r in json.loads(file.read_text())["rows"]:
            weights = load(file.parent / (r["arm"] + ".pt"), 12, r["model"])
            p = independent(d.X, weights)
            table = Table(d.X, p)
            saved = np.load(file.parent / (r["arm"] + ".npz"))
            assert table.id == r["table"] and np.array_equal(
                saved["category"], partition(case.old, p, d.y)
            )
            assert sum(v.holds(d, p) for v in case.rules) == r["kept"]
            assert case.passes(p) == r["guard"]
            assert (
                table.check(
                    d.X[case.target.sample], case.target.fixed, case.target.label
                ).status
                == r["proof"]["status"]
            )
        solver = json.loads((file.parent / "analysis.json").read_text())["solver"]
        if solver["status"] == "PROVED":
            w = quantize(case.parent)
            step = solver["rounds"][-1]["step"]
            w[-1][0][1] += step[:-1]
            w[-1][1][1] += step[-1]
            pred = independent(d.X, w)
            assert dependence(d, pred, mutable(d))["pairs"] == 0
            assert all(pred[j] == d.y[j] for j in solver["required"])
            print(
                "globally invariant",
                case.seed,
                "step",
                step,
                "class counts",
                np.bincount(pred),
                "edits",
                int((case.old != pred).sum()),
                flush=True,
            )
        print(file.parent.name, "geometry", flush=True)


def patch() -> None:
    torch.set_num_threads(2)
    for task in ("mnist", "fashion"):
        raw, y = read(task)
        for src in sorted((A / "images_v1").glob(task + "_*_0")):
            info = json.loads((src / "done.json").read_text())
            rep = info["sources"]["repair"][:128]
            dev = info["sources"]["dev"]
            x = torch.nn.functional.pad(
                torch.Tensor(raw[rep][:, None]) / 255, (2, 2, 2, 2)
            )
            z = torch.nn.functional.pad(
                torch.Tensor(raw[dev][:, None]) / 255, (2, 2, 2, 2)
            )
            net = model(info["architecture"])
            net.load_state_dict(torch.load(src / "base.pt", weights_only=True))
            root = A / "patch_v2" / src.name
            archived = np.load(root / "audit.npz")["numerators"]
            for c in range(8):
                value = paint(x, torch.full((128,), c))
                fresh = np.concatenate(
                    [integer_scores(net, t) for t in value.split(16)]
                )
                assert np.array_equal(fresh, archived[c])
            p = archived.argmax(2)
            for folder in (root, A / "patch_controls" / src.name):
                run = json.loads((folder / "done.json").read_text())
                assert run["parent"] == digest((src / "base.pt").read_bytes())
                for i, s in run["selected"]:
                    a = int(y[rep[i]] % 2) * 7
                    r = 7 - a
                    assert p[r, i] != y[rep[i]] == p[a, i]
                    mask = a ^ s["verified"]
                    assert np.all(p[((np.arange(8) ^ r) & mask) == 0, i] == p[r, i])
                    for m in range(8):
                        if m.bit_count() < mask.bit_count():
                            assert np.any(
                                p[((np.arange(8) ^ r) & m) == 0, i] != p[r, i]
                            )
                        if m.bit_count() < (a ^ s["contrast"]).bit_count():
                            assert p[a ^ m, i] == p[a, i]
                    if "random_size" in s:
                        assert (
                            (a ^ s["random_size"]).bit_count()
                            == (a ^ s["occlusion_size"]).bit_count()
                            == mask.bit_count()
                        )
                for row in run["rows"]:
                    key = row["method"]
                    path = folder / (key + ".pt")
                    assert (
                        digest(path.read_bytes()) == row["sha"]
                        and len(row["curve"]) == 38
                    )
                    net.load_state_dict(torch.load(path, weights_only=True))
                    pred = np.load(folder / (key + ".npy"))
                    for c in range(8):
                        q = (
                            scores(net, paint(z, torch.full((len(dev),), c)))
                            .argmax(1)
                            .numpy()
                        )
                        assert np.array_equal(q, pred[c])
                    assert (
                        np.mean(
                            pred[7 * (1 - y[dev] % 2), np.arange(len(dev))] == y[dev]
                        )
                        == row["reverse"]
                    )
            print(src.name, "patches replayed", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    geometry()
    for f in (A / "operators_v1").glob("*/summary.json"):
        result = checked_summary(f)
        for e in result.evaluated:
            a = load(f.parent / (e.method + ".pt"), 12, e.checkpoint)
            b = np.load(A / "geometry_v2" / "11" / (e.method + ".npz"))["pred"]
            assert np.array_equal(exact(load_case(11).d.X, a).argmax(1), b)
        print("Operator equivalence", result.selected, flush=True)
    patch()
