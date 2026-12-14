"""Read-only replay. Record hashes only for a new archive."""

import hashlib
import sys
from itertools import product

import numpy as np
import torch

from acquisition.core import primes
from conflicts.exact import masks
from conflicts.route import LOCAL
from controller.analysis import read
from controller.base import OUT, ROOT, H, X, changes, net, pred, tasks
from controller.decision import bonuses, options
from openworld.world import HIDDEN


def replay(path, x=X):
    m = net(0)
    m.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True))
    return pred(m, x)


def check(row, p, z, y, test):
    for key, value in changes(z, p, y, test).items():
        assert row[key] == value


def certificates(a, y):
    e = masks(H[:, a["u"]] != y)
    for m in map(int, a["mus"]):
        overlaps = set(e & m)
        assert 0 not in overlaps
        assert all(1 << i in overlaps for i in range(len(y)) if m >> i & 1)
    assert set(a["mcs"]) == {m for m in set(e) if np.all((e & m != e) | (e == m))}


def flip(x):
    x = x[x != 0]
    return np.mean(
        np.abs(np.array(list(product([-1, 1], repeat=len(x)))) @ x)
        >= abs(x.sum()) - 1e-12
    )


def main():
    a, b, c = map(read, ["matched", "cycles", "decisions"])
    assert (len(a), len(b), len(c)) == (640, 288, 96)
    count = 0
    for r in a:
        tag = f"{r.seed}-{r.source}"
        with (
            np.load(LOCAL / tag / "audit.npz") as h,
            np.load(ROOT / "e1" / f"{tag}-{r.condition}-{r.mode}.npz") as f,
        ):
            u = h["u"] % 32
            assert r.access == (
                r.condition == "sharedSensor"
                and len(set(zip(u, h["y"], strict=True))) > len(set(u))
            )
            z = replay(
                ROOT / "e1" / f"{tag}-{r.condition}-{r.mode}", X if r.access else HIDDEN
            )
            assert np.array_equal(f["pred"], z)
            assert np.array_equal(z[h["pool"]], f["teacher"][h["pool"]])
            count += int(np.array_equal(z, f["teacher"]))
            check(r, h["p"], z, h["truth"], h["test"])
    print(
        "E1 identical on cube",
        count,
        "sensor clean/noisy",
        *[
            a.access[(a.source == s) & (a.mode == "all")].sum()
            for s in ["clean", "noise"]
        ],
    )
    print("common E1 seconds", a.common.sum() / 8)
    transitions: dict[tuple[str, str], list[int]] = {}
    for seed, _, y, pool, test, k in tasks():
        d = ROOT / "e2" / str(seed)
        first = replay(d / "parent")
        for mode in ["all", "prob", "distance", "verified"]:
            u = pool[:16]
            p = first
            for r in b[(b.seed == seed) & (b.mode == mode)]:
                assert r.i in pool and r.i not in u
                u = np.r_[u, r.i]
                path = d / f"{mode}{r.t}"
                z = replay(path)
                with np.load(path.with_suffix(".npz")) as f:
                    assert np.array_equal(u, f["u"]) and np.array_equal(z, f["pred"])
                    assert np.array_equal(primes(p), f["before"]) and np.array_equal(
                        primes(z), f["after"]
                    )
                    certificates(f, y[u])
                check(r, p, z, y, test)
                p = z
        for s in ["clean", "noise"]:
            path = ROOT / "e3" / f"{seed}-{s}"
            u = pool[:16]
            obs = y[u].copy()
            if s == "noise":
                obs[k] ^= 1
            actions, v, tables = options(pool, u, obs)
            bonus, _, _ = bonuses(actions, tables[1][0], u, obs)
            with np.load(path.with_suffix(".npz")) as f:
                assert (
                    np.array_equal(u, f["u"])
                    and np.allclose(v, f["v"])
                    and np.allclose(bonus, f["bonus"])
                )
                certificates(f, obs)
            for r in c[(c.seed == seed) & (c.source == s)]:
                j = np.argmax(v + (0.01 * bonus if r.mode == "formal" else 0))
                assert actions[j] == (r.action, r.x)
                table = tables[j][int(y[r.x]) if r.x >= 0 else 0]
                move = changes(table, tables[0][0], y, test)
                totals = transitions.setdefault((s, str(r.mode)), [0, 0])
                totals[0] += move["lost"]
                totals[1] += move["fixed"]
                assert r.error == np.mean(table[test] != y[test])
                assert r.student == np.mean(
                    replay(path.parent / (path.name + "-" + r.mode))[test] != y[test]
                )
    print("E3 lost/fixed vs keep", transitions)
    h = a[(a.source == "clean") & (a.condition == "sharedSensor")]
    for z in [h, b[b.t == 3], c]:
        f = z[np.isin(z.mode, ["all", "formal"])]
        g = z[np.isin(z.mode, ["distance", "prob"] if z is c else ["distance"])]
        assert np.array_equal(f.seed, g.seed)
        x = f.error - g.error
        if z is c:
            print("E3 changed action class", sum(f.action != g.action))
            x = x.reshape(-1, 2).mean(1)
        print("paired sign flip", flip(x))
        if z is not c:
            print("stratum differences", x.reshape(4, -1).mean(1))
    for mode in ["distance", "prob"]:
        same = (b.i[b.mode == "all"] == b.i[b.mode == mode]).reshape(-1, 3).all(1)
        t = b[b.t == 3]
        print(
            "E2 identical query sequences",
            mode,
            same.sum(),
            (t.error[t.mode == "all"] - t.error[t.mode == mode])[same].mean(),
        )
    files = [
        *OUT.glob("*.csv"),
        *ROOT.rglob("*.npz"),
        *ROOT.rglob("*.pt"),
        *LOCAL.glob("*/audit.npz"),
        *LOCAL.glob("*/proof.json"),
        LOCAL.parent.parent / "conflicts/sensitivity.csv",
    ]
    print("verified", len(files), "files")
    content = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(files)
    )
    manifest = OUT / "manifest.sha256"
    if sys.argv[1:] == ["--record"]:
        with manifest.open("x") as stream:
            stream.write(content)
    else:
        assert manifest.read_text() == content


if __name__ == "__main__":
    main()
