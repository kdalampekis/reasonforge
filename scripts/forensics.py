import json
from pathlib import Path

import numpy as np
import torch
from audit import audit

from reasonforge.core import Table, digest
from reasonforge.data import world
from reasonforge.explain import certify, independence
from reasonforge.solver import Layers, encode, exact, query
from reasonforge.training import network, quantize


def independent(X: np.ndarray, layers: Layers) -> np.ndarray:
    h = X.astype(float)
    bound = 1
    for k, (w, b) in enumerate(layers):
        bound = (
            bound * int(np.abs(w).max()) * w.shape[1] + int(np.abs(b).max()) * 256**k
        )
        if bound >= 2**53:
            raise OverflowError
        h = h @ (w.T / 256) + b / 256
        if k < len(layers) - 1:
            h = np.maximum(h, 0)
    assert np.array_equal(h * 256 ** len(layers), exact(X, layers))
    return (h[:, 1] > h[:, 0]).astype(int)


def load(path: Path, n: int, sha: str) -> Layers:
    assert digest(path.read_bytes()) == sha
    m = network(n, 0)
    m.load_state_dict(torch.load(path, weights_only=True))
    return quantize(m)


def retry(t: Table, x: np.ndarray, S: tuple[int, ...], c: int, layers: Layers) -> dict:
    finite = t.check(x, S, c)
    if finite.witness is not None:
        return {"via": "subset", "status": "REFUTED", "witness": finite.witness}
    rng = np.random.default_rng(440)
    for k in range(8):
        z = rng.integers(2, size=(4096, len(x)))
        z[:, list(S)] = x[list(S)]
        bad = np.flatnonzero(exact(z, layers).argmax(1) != c)
        if len(bad):
            return {
                "via": "completion",
                "draw": 4096 * k + int(bad[0]) + 1,
                "status": "REFUTED",
                "witness": z[bad[0]].tolist(),
            }
    return {
        "via": "Z3",
        **query(
            x,
            S,
            c,
            lambda v: encode(v, layers),
            lambda z: int(exact(z[None], layers).argmax(1)[0]),
            10000,
        ).model_dump(),
    }


def main() -> None:
    torch.set_num_threads(1)
    root = Path("artifacts/pilot_v1")
    rows = audit(root)
    checks = []
    for path in sorted(root.glob("D*/done.json")):
        p = path.parent
        d = world(p.name[:2])
        e = json.loads((p / "evidence.json").read_text())
        S = tuple(e["S"])
        x, c = d.X[e["sample"]], e["class"]
        assert np.array_equal(x, e["x"])
        for row in json.loads(path.read_text())["rows"]:
            arm = row["method"]
            data = json.loads((p / f"{arm}.json").read_text())
            assert data["row"] == row
            w = load(p / f"{arm}.pt", len(x), row["model"])
            t = Table(d.X, independent(d.X, w))
            certify(t, e["sample"], tuple(row["new"]))
            assert independence(t, d.mask) == row["dependence"]
            r = t.check(x, S, c)
            assert r.query == data["queries"][0]["query"] and r.status == row["status"]
            box = data["full"]
            assert box["status"] == row["box"]
            item = {
                "run": p.name,
                "arm": arm,
                "model": row["model"],
                "domain": e["world"]["domain"],
                "finite": r.status,
                "query": box["query"],
                "historical": box["status"],
            }
            if box["status"] == "UNKNOWN":
                item["retry"] = retry(t, x, S, c, w)
                box = item["retry"]
                print(p.name, arm, box["via"], box["status"], flush=True)
            if box["status"] == "REFUTED":
                z = np.array(box["witness"])
                assert np.isin(z, [0, 1]).all() and all(z[i] == x[i] for i in S)
                assert independent(z[None], w)[0] != c
            checks.append(item)
    d = world("D1")
    for file in Path("artifacts/f2_v1").glob("*/results.json"):
        a = json.loads(file.read_text())
        pool = np.load(file.parent / "splits.npz")["repair"]
        for r in a["arms"]:
            w = load(file.parent / (r["arm"] + ".pt"), 64, r["hash"])
            t = Table(d.X, independent(d.X, w))
            for i, s in zip(pool, r["reasons"]):
                certify(t, int(i), tuple(s))
            assert [independence(t, m) for m in (d.mask, (5, 16, 61))] == r["pairs"]
            assert (
                t.check(d.X[a["sample"]], tuple(a["S"]), a["class"]).status
                == r["target"]["status"]
            )
    d = world("D0")
    for path in Path("artifacts/head_v1").glob("*.json"):
        h = json.loads(path.read_text())
        if h["status"] != "OPTIMAL":
            continue
        w = load(root / path.stem / "I0.pt", 12, h["parent"])
        w[-1][0][1] += h["step"][:-1]
        w[-1][1][1] += h["step"][-1]
        t = Table(d.X, independent(d.X, w))
        assert t.id == h["table"] and all(
            t.y[int(i)] == c for i, c in h["labels"].items()
        )
    assert len(rows) == len(checks) == 74 and sum("retry" in v for v in checks) == 7
    Path("results/p3/audit.json").write_text(json.dumps(checks, indent=2))
    print("74 pilot, 10 F2 and 2 head functions replayed")


if __name__ == "__main__":
    main()
