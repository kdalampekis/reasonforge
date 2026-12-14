"""Audit archived outputs. Run without -O. No fit or search timing."""

import csv
import hashlib
import json
import sys

import numpy as np

from internal.domain import SEEDS
from learning.formal import minimal
from synthesis.guided import POLICIES, certificate, feedback, gate, requests
from synthesis.model import OLD, OUT, ROOT, decisions, load, replay_mask, save


def rows(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def audit():
    assert __debug__
    record = "--record" in sys.argv
    files = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix != ".so"]
    files.extend(
        OLD / str(i) / n
        for i in SEEDS
        for n in ["log.json", "parent.pt", "domain.npz", "frontier.npz"]
    )
    files.extend(p for p in OUT.glob("*.csv") if p.name != "frontiers.csv")
    digest = "".join(
        hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p) + "\n"
        for p in sorted(files)
    )
    out = OUT / "manifest.sha256"
    if not record:
        assert out.read_text() == digest
    methods = rows("methods")
    timings = rows("timings")
    assert len(methods) == 224 and len(timings) == 2464
    assert [{k: str(v) for k, v in r.items()} for r in gate(methods)] == rows("gates")
    for r in methods:
        samples = [
            int(t["ns"])
            for t in timings
            if all(t[k] == r[k] for k in ("seed", "kind", "mode"))
        ]
        assert len(samples) == 11 and np.median(samples) / 1000 == float(r["medianUS"])
    for r in rows("milp"):
        a = np.load(ROOT / (r["seed"] + "-" + r["width"]) / "milp.npz")
        err = (a["z"] > 0) != a["y"]
        bad = (a["h"] @ (a["w"] * (~a["cut"])) + a["b"] > 0) != a["y"]
        assert not (bad & ~err).any() and (err & ~bad).sum() == int(r["accepted"])
    fronts = []
    book = {}
    certs: list[dict] = []
    ids = np.arange(65536)
    bits = (ids[:, None] >> np.arange(16)) & 1
    for i in SEEDS:
        model, X, y, A = load(i)
        d = ROOT / f"{i}-16"
        f = np.load(d / "front.npz")
        old = np.load(OLD / str(i) / "frontier.npz")
        assert np.array_equal(f["constraints"], A)
        truth = np.zeros(len(f["best"]), int)
        np.maximum.at(truth, old["damaged"], old["corrected"])
        assert np.array_equal(np.maximum.accumulate(truth), f["best"])
        for j in f["breaks"]:
            mask = int(f["masks"][j])
            replay_mask(model, X, y, A, mask)
            assert old["damaged"][mask] == j and old["corrected"][mask] == f["best"][j]
            fronts.append(
                {"seed": i, "damage": j, "corrected": f["best"][j], "mask": mask}
            )
        data = json.loads((d / "reason.json").read_text())
        book[str(i)] = data
        for kind, g in requests(i, A).items():
            info = data[kind]
            ref = info["reference"]
            required = set(np.flatnonzero(A[:, 0] >= 0)) | {g}

            def satisfy(j, A=A):
                return A[j, 0] + bits @ A[j, 1:] >= 0

            ok = ids[(old["damaged"] == 0) & satisfy(g)]
            assert ok.tolist() == ref["feasible"]
            assert info["goal"] == g
            if len(ok):
                assert minimal(np.isin(ids, ok)) == ref["minimal"]
                count = bits[ok].sum(1)
                assert ok[count == count.min()].tolist() == ref["minimum"]
                cuts = [set(np.flatnonzero(bits[j])) for j in ok]
                assert sorted(set.intersection(*cuts)) == ref["necessary"]
                union = sorted(set.union(*cuts))
                assert [
                    [a, b]
                    for a in union
                    for b in union
                    if a < b and all(not {a, b} <= c for c in cuts)
                ] == ref["incompatible"]
            else:
                assert all(
                    ref[k] is None
                    for k in ("minimal", "minimum", "necessary", "incompatible")
                )
            assert all(
                [e["mask"] for e in info[m]] == [e["mask"] for e in info["complete"]]
                for m in ["near", "sufficient"]
            )
            for mode in POLICIES:
                alive = satisfy(g)
                active = {g}
                events = info[mode]
                for e in events:
                    ix = ids[alive]
                    mask = int(ix[np.argmin(np.bitwise_count(ix))])
                    assert mask == e["mask"]
                    pred = decisions(A, mask, y)
                    w = min(j for j in required if pred[j] != y[j])
                    add, s, n = feedback(mode, pred, int(w))
                    assert e["w"] == w and s == e["terms"] and n == e["clauses"]
                    assert set(e["added"]) == (set(add) & required) - active
                    for j in e["added"]:
                        alive &= satisfy(j)
                        active.add(j)
                if mode == "complete":
                    certs.extend(
                        dict(seed=i, kind=kind, goal=g, step=k, **z)
                        for k, z in enumerate(certificate(A, g, events))
                    )
                if mode == "direct":
                    alive &= old["damaged"] == 0
                ix = ids[alive]
                best = int(ix[np.argmin(np.bitwise_count(ix))]) if len(ix) else -1
                (r,) = [
                    r
                    for r in methods
                    if int(r["seed"]) == i and r["kind"] == kind and r["mode"] == mode
                ]
                assert best == ref["optimum"] == int(r["mask"]) and len(
                    events
                ) + 1 == int(r["calls"])

    def strings(data):
        return [{k: str(v) for k, v in r.items()} for r in data]

    assert strings(certs) == rows("feedback")
    if record:
        save("frontiers", fronts)
        with (OUT / "certificates.json").open("x") as f:
            json.dump(book, f)
        with out.open("x") as f:
            f.write(digest)
    assert strings(fronts) == rows("frontiers")
    assert book == json.loads((OUT / "certificates.json").read_text())
    print(len(files), len(fronts), len(certs), "verified")


if __name__ == "__main__":
    audit()
