import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

from openworld.analysis import read
from openworld.expand import expand
from openworld.world import ARMS, HIDDEN, ROOT, H, X, net, targets


def main():
    files = sorted(
        [*ROOT.rglob("*.npz"), *ROOT.rglob("*.pt"), *Path("openworld").glob("*.csv")]
    )
    digest = "".join(
        hashlib.sha256(f.read_bytes()).hexdigest() + "  " + str(f) + "\n" for f in files
    )
    out = Path("openworld/manifest.sha256")
    if "--record" not in sys.argv:
        assert out.read_text() == digest
    det = read("detection")
    ev = read("evaluation")
    for seed, kind, y, pool, test in targets():
        path = ROOT / str(seed)

        def infer(name, path=path, seed=seed, x=HIDDEN):
            m = net(seed)
            m.load_state_dict(torch.load(path / (name + ".pt"), weights_only=True))
            return m(x).detach().flatten()

        parent = infer("parent")
        for arm in ARMS:
            with np.load(path / (arm + ".npz")) as f:
                u = f["u"]
                z = f["z"]
                assert np.array_equal(parent, z[0]) and np.array_equal(
                    infer(arm), z[-1]
                )
                assert np.array_equal(z[:, :32], z[:, 32:])
                assert (
                    len(set(u)) == 16 and set(u) <= set(pool) and not set(test) & set(u)
                )
                assert np.array_equal(y[u], f["labels"])
                # First rejection is the latest first mismatch among all original functions.
                bad = H[:, u] != y[u]
                first = max(0, int(bad.argmax(1).max()) - 5) if bad.any(1).all() else 11
                assert det.first[(det.seed == seed) & (det.arm == arm)][0] == first
                if arm not in ["entropy", "hybrid"]:
                    continue
                d = dict(zip(u, y[u], strict=True))
                tables, idx, best, orders, info = expand(z[-1] > 0, d, pool)
                with np.load(path / (arm + "search.npz")) as a:
                    assert np.array_equal(tables[idx], a["spec"])
                    assert np.array_equal(
                        a["selected"], tables[[r["choice"] for r in orders]]
                    )
                if arm != "hybrid":
                    continue
                x = X if info["reveal"] else HIDDEN
                with np.load(path / "outputs.npz") as outputs:
                    for method in outputs.files:
                        if method == "direct":
                            p = tables[idx]
                        elif method == "hybrid":
                            p = np.where(
                                best.max(0) == best.min(0),
                                tables[idx],
                                outputs["replay"],
                            )
                        else:
                            pred = infer("out" + method, x=x)
                            if method == "residual":
                                pred += torch.tensor(z[-1])
                            p = pred.numpy() > 0
                        assert np.array_equal(p, outputs[method])
                        assert (p[test] != y[test]).mean() == ev.error[
                            (ev.seed == seed) & (ev.method == method)
                        ][0]
    if "--record" in sys.argv:
        with out.open("x") as f:
            f.write(digest)
    print(len(files), "verified")


if __name__ == "__main__":
    main()
