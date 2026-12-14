import csv
import hashlib
import json
import sys

import numpy as np
import torch

from acquisition.core import net
from direct.engine import ARMS, MENU, OUT, ROOT, I, cover, edges, panel, predict, primes


def save(name, rows):
    with (OUT / (name + ".csv")).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def replay(path):
    m = net(0)
    m.load_state_dict(torch.load(path.with_suffix(".pt"), weights_only=True))
    p = predict(m)
    # Check monochromatic coverage of the cube.
    r = primes(p)
    assert np.all(cover(r).any(0))
    assert np.all(~cover(r) | (p == r[:, 2, None]))
    return p


def measure(seed, arm, regime, t, p, y, test, bits, rules, old, corrected):
    r = primes(p)
    a = cover(r)
    bad = (a & (r[:, 2, None] != y)).any(1)
    ok = p == y
    return {
        "seed": seed,
        "arm": arm,
        "regime": regime,
        "t": t,
        "error": 1 - ok[test].mean(),
        "lost": sum((old[test] == y[test]) & ~ok[test]),
        "fixed": sum((old[test] != y[test]) & ok[test]),
        "relapse": sum(corrected[test] & ~ok[test] & (old[test] == y[test])),
        "bad": sum(bad),
        "terms": len(r),
        "coverage": a[~bad].any(0).mean(),
        "shortcut": edges(p, I, bits[0]).mean(),
        "other": edges(p, I, bits[1]).mean(),
        "migration": sum(~edges(old, I, bits[1]) & edges(p, I, bits[1])) // 2,
        "A": int(p[rules[0]].all()),
        "BD": int(p[rules[1]].all()),
    }


def audit():
    rows = []
    for seed, y, pool, u, rules, bits in panel():
        d = ROOT / str(seed)
        test = I[~np.isin(I, pool)]
        first = replay(d / "parent")
        for regime in ["fixed", "active"]:
            for arm in ARMS:
                old = first
                corrected = np.zeros(64, bool)
                prior = u
                for t in range(1, 5):
                    path = d / f"{regime}-{arm}-{t}"
                    p = replay(path)
                    with np.load(path.with_suffix(".npz")) as f:
                        v = f["u"]
                        assert (
                            np.array_equal(v[:-3], prior)
                            and len(set(v)) == 12 + 3 * t
                            and np.isin(v, pool).all()
                        )
                        if regime == "fixed":
                            assert np.array_equal(
                                v[12:], pool[~np.isin(pool, u)][: 3 * t]
                            )
                        assert np.array_equal(p, f["pred"]) and np.array_equal(
                            primes(p), f["after"]
                        )
                        menu = arm in ["formal", "constrained"]
                        rec = f["records"]
                        j = rec[:, int(arm == "formal")].argmax()
                        assert str(f["choice"]) == (MENU[j] if menu else arm)
                        z = measure(
                            seed,
                            arm,
                            regime,
                            t,
                            p,
                            y,
                            test,
                            bits,
                            rules,
                            old,
                            corrected,
                        )
                        z.update(
                            parent=(first[test] != y[test]).mean(),
                            choice=str(f["choice"]),
                            novel=len(f["novel"]),
                            switch=int(rec[:, 0].argmax() != rec[:, 1].argmax()),
                            project=int(rec[j, 2]),
                            seconds=float(f["total"]),
                        )
                        rows.append(z)
                        corrected |= (old != y) & (p == y)
                        old = p
                        prior = v
    toy = json.loads((ROOT / "toy/trace.json").read_text())
    for mode, t, a, b, c, err, deps in toy:
        if t == 32:
            p = replay(ROOT / "toy" / mode)
            assert sum(p != ((I & 3) != 0)) == err
            print(mode, a, b, c, err, deps)
    save("states", rows)
    save(
        "toy",
        [
            dict(
                zip(
                    ["arm", "step", "A", "B", "C", "errorCount", "flips"],
                    v,
                    strict=True,
                )
            )
            for v in toy
        ],
    )


def analysis():
    a = np.genfromtxt(
        OUT / "states.csv", names=True, dtype=None, encoding="utf8", delimiter=","
    ).view(np.recarray)
    rng = np.random.default_rng(1817)
    rows = []
    contrasts = []
    for regime in ["fixed", "active"]:
        data = {}
        for arm in ARMS:
            z = a[(a.arm == arm) & (a.regime == regime)]
            final = z[z.t == 4]
            data[arm] = final.error
            curve = z.error.reshape(-1, 4)
            hit = np.c_[z.parent[z.t == 1], curve] <= 0.125
            times = hit.argmax(1)[hit.any(1)]
            rows.append(
                dict(
                    regime=regime,
                    arm=arm,
                    parent=final.parent.mean(),
                    **{"t" + str(i + 1): x for i, x in enumerate(curve.mean(0))},
                    **{
                        k: final[k].mean()
                        for k in [
                            "bad",
                            "terms",
                            "coverage",
                            "shortcut",
                            "other",
                            "A",
                            "BD",
                        ]
                    },
                    **{
                        k: z[k].sum()
                        for k in [
                            "lost",
                            "fixed",
                            "relapse",
                            "migration",
                            "switch",
                            "project",
                            "seconds",
                        ]
                    },
                    triggered=sum(z.novel > 0),
                    reached=len(times),
                    meanLabels=12 + 3 * times.mean(),
                    meanUpdates=16 + 8 * times.mean(),
                )
            )
        for x, y in [
            ("fresh", "shuffled"),
            ("fresh", "semantic"),
            ("formal", "constrained"),
            ("fresh", "frozen"),
            ("trigger", "fresh"),
            ("fresh", "single"),
            ("fresh", "ordinary"),
            ("formal", "projection"),
            ("formal", "semantic"),
            ("fresh", "probability"),
        ]:
            diff = data[x] - data[y]
            means = np.mean(
                [rng.choice(v, (10000, 8)).mean(1) for v in diff.reshape(3, 8)], 0
            )
            lo, hi = np.percentile(means, [2.5, 97.5])
            contrasts.append(
                {
                    "regime": regime,
                    "method": x,
                    "control": y,
                    "diff": diff.mean(),
                    "lo": lo,
                    "hi": hi,
                    "wins": sum(diff < 0),
                    "ties": sum(diff == 0),
                    "losses": sum(diff > 0),
                }
            )
    save("summary", rows)
    save("contrasts", contrasts)


def manifest(record):
    files = sorted([*ROOT.rglob("*"), *OUT.glob("*.csv")])
    s = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n"
        for p in files
        if p.is_file()
    )
    path = OUT / "manifest.sha256"
    if record:
        with path.open("x") as f:
            f.write(s)
    else:
        assert s == path.read_text()
    print("verified", len(s.splitlines()))


if __name__ == "__main__":
    if "--record" in sys.argv:
        audit()
        analysis()
        manifest(True)
    else:
        manifest(False)
