import json
import time

import numpy as np

from conflicts.analysis import read
from conflicts.route import LOCAL, G, H, rank
from controller.base import ROOT, X, changes, save, student, teach
from openworld.world import HIDDEN


def main():
    path = ROOT / "e1"
    path.mkdir(parents=True)
    previous = read("sensitivity")
    rows = []
    for d in sorted(LOCAL.iterdir()):
        tag, src = d.name.split("-")
        seed = int(tag)
        with np.load(d / "audit.npz") as a:
            u, y, pool, p, truth, test = [
                a[k] for k in ["u", "y", "pool", "p", "truth", "test"]
            ]
        start = time.perf_counter()
        b = json.loads((d / "proof.json").read_text())
        orders = rank(u, y, pool, p, b)
        perm = np.random.default_rng(seed).permutation(16)

        def shuffle(mask, perm=perm):
            return sum(1 << int(j) for i, j in enumerate(perm) if mask >> i & 1)

        fake = {k: [shuffle(m) for m in b[k]] for k in ["minimum", "mus"]}
        orders["shuffle"] = rank(u, y, pool, p, fake)["all"]
        collision = len(set(zip(u % 32, y, strict=True))) > len(set(u % 32))
        common = time.perf_counter() - start
        for cond in ["noSensor", "sharedSensor"]:
            access = cond == "sharedSensor" and collision
            x = X if access else HIDDEN
            results = {}
            for mode in ["distance", "prob", "all", "shuffle"]:
                j = 3 if access else next(int(i) for i in orders[mode] if i != 3)
                if not b["mus"]:
                    j = 4
                teacher = teach((G + [H])[j], u, y, pool, p)
                if mode != "shuffle":
                    expected = previous.error[
                        (previous.method == mode)
                        & (previous.source == src)
                        & (previous.seed == seed)
                        & (previous.condition == cond)
                    ]
                    assert (
                        len(expected) == 1
                        and expected[0] == (teacher[test] != truth[test]).mean()
                    )
                key = f"{d.name}-{cond}-{mode}"
                start = time.perf_counter()
                z = student(seed, x, teacher, pool, path / (key + ".pt"))
                elapsed = time.perf_counter() - start
                np.savez(path / (key + ".npz"), teacher=teacher, pred=z)
                results[mode] = (teacher[pool], z)
                same = np.array_equal(teacher[pool], results["distance"][0])
                if same:
                    assert np.array_equal(z, results["distance"][1])
                rows.append(
                    dict(
                        seed=seed,
                        source=src,
                        condition=cond,
                        access=int(access),
                        mode=mode,
                        choice=j,
                        common=common,
                        seconds=elapsed,
                        same=int(same),
                        symbolic=(teacher[test] != truth[test]).mean(),
                        fidelity=(z[pool] == teacher[pool]).mean(),
                        **changes(z, p, truth, test),
                    )
                )
    save("matched", rows)


if __name__ == "__main__":
    main()
