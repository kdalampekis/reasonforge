import hashlib
import sys

import numpy as np
import torch

from acquisition.core import (
    ARMS,
    FORM,
    OUT,
    ROOT,
    F,
    I,
    logits,
    members,
    net,
    primes,
    state,
    version,
)
from acquisition.summary import read
from acquisition.synthesis import compile_net
from learning.formal import reasons


def main():
    files = sorted([*ROOT.glob("*/*"), *OUT.glob("*.csv")])
    digest = "".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f) + "\n" for f in files
    )
    out = OUT / "manifest.sha256"
    if "--record" not in sys.argv:
        assert out.read_text() == digest
    stats = read("status")
    perf = read("performance")
    proof = read("proofs")
    for path in sorted(ROOT.iterdir()):
        seed = int(path.name)

        def replay(name, seed=seed, path=path):
            m = net(seed)
            m.load_state_dict(torch.load(path / (name + ".pt"), weights_only=True))
            return logits(m)

        with np.load(path / "split.npz") as s:
            y = F[s["target"]]
            pool, test, original = s["pool"], s["test"], s["original"]
            z = replay("parent")
            assert np.array_equal(z, s["z"]) and not set(pool) & set(test)
            assert len(set(pool) | set(test)) == 64
            for x in pool:
                assert (
                    sorted(int(r[0]) for r in original if x in members(r, I))
                    == reasons(z > 0, x)[0]
                )
        checks = proof[proof.seed == seed]
        assert len(checks) == len(original)
        for name in ARMS:
            with np.load(path / (name + ".npz")) as a:
                assert np.array_equal(replay(name), a["hist"][-1])
                assert np.array_equal(a["hist"][0], z)
                for j, p in enumerate(a["hist"]):
                    u = a["u"][: 8 + j]
                    d = dict(zip(u, y[u], strict=True))
                    statuses = [state(r, pool, d) for r in original]
                    row = stats[
                        (stats.seed == seed) & (stats.mode == name) & (stats.step == j)
                    ][0]
                    assert row.versions == len(version(d))
                    for k in ["unknown", "partial", "legitimate", "defective"]:
                        assert row[k] == statuses.count(k)
                    assert all(
                        (v != "legitimate" or c.valid)
                        and (v != "defective" or not c.valid)
                        for v, c in zip(statuses, checks, strict=True)
                    )
                    assert (
                        perf.error[
                            (perf.seed == seed) & (perf.mode == name) & (perf.step == j)
                        ][0]
                        == ((p[test] > 0) != y[test]).mean()
                    )
                    q = primes(p > 0)
                    for x in pool[:8]:
                        assert (
                            sorted(int(r[0]) for r in q if x in members(r, I))
                            == reasons(p > 0, x)[0]
                        )
        with np.load(path / "outputs.npz") as outputs:
            for src in ["points", "rules"]:
                with np.load(path / (src + ".npz")) as a:
                    u = a["u"]
                    assert (
                        len(set(u)) == 16
                        and set(u) <= set(pool)
                        and np.array_equal(a["labels"], y[u])
                    )
                    v = version(dict(zip(u, y[u], strict=True)))
                    expected = v[(v[:, pool] != (z[pool] > 0)).sum(1).argmin()]
                    assert np.array_equal(expected, outputs[src + "direct"])
                    assert np.array_equal(
                        expected,
                        compile_net(FORM[np.flatnonzero((F == expected).all(1))[0]]),
                    )
                    for arm in ["scratch", "semantic", "warm", "student"]:
                        assert np.array_equal(replay(src + arm) > 0, outputs[src + arm])
                    assert np.array_equal(
                        outputs[src + "hybrid"],
                        np.where(v.min(0) == v.max(0), expected, outputs[src + "warm"]),
                    )
    if "--record" in sys.argv:
        with out.open("x") as f:
            f.write(digest)
    print(len(files), "hashes verified")


if __name__ == "__main__":
    main()
