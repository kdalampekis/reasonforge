import time

import numpy as np
import torch

from acquisition.core import FORM, ROOT, B, F, X, logits, net, save, train, version


def compile_net(terms):
    # A hidden threshold counts literal agreements. Either active gate suffices.
    m, a = np.array(terms).T
    W = B[m] * (2 * B[a] - 1)
    w = torch.tensor(W, dtype=torch.double)
    bias = torch.tensor(1 - B[m].sum(1), dtype=torch.double)
    hidden = (X @ w.T + bias > 0).double()
    return (hidden.sum(1) > 0.5).numpy()


def main():
    records = []
    for path in sorted(ROOT.iterdir()):
        seed = int(path.name)
        with np.load(path / "split.npz") as data:
            pool = data["pool"]
            orig = data["z"] > 0
        state = torch.load(path / "parent.pt", weights_only=True)
        outputs: dict = {}
        for source in ["rules", "points"]:
            with np.load(path / (source + ".npz")) as data:
                d = dict(zip(data["u"], data["labels"], strict=True))
                cert = data["cert"].tolist()
            assert len(d) == 16 and set(d) <= set(pool)
            start = time.perf_counter()
            V = version(d)
            teacher = V[(V[:, pool] != orig[pool]).sum(1).argmin()]
            idx = int(np.flatnonzero((F == teacher).all(1))[0])
            synthesis = compile_net(FORM[idx])
            assert np.array_equal(synthesis, teacher)
            fixed = V.min(0) == V.max(0)
            build = time.perf_counter() - start
            for arm in ["scratch", "warm", "semantic", "student", "hybrid", "direct"]:
                start = time.perf_counter()
                if arm == "direct":
                    p = synthesis
                elif arm == "hybrid":
                    p = np.where(fixed, teacher, outputs[source + "warm"])
                else:
                    model = net(seed)
                    if arm in ["warm", "semantic"]:
                        model.load_state_dict(state)
                    labels = (
                        {int(i): int(teacher[i]) for i in pool}
                        if arm == "student"
                        else d
                    )
                    train(model, labels, 80, cert if arm == "semantic" else ())
                    torch.save(model.state_dict(), path / (source + arm + ".pt"))
                    p = logits(model) > 0
                outputs[source + arm] = p
                records.append(
                    {
                        "seed": seed,
                        "source": source,
                        "arm": arm,
                        "teacher": idx,
                        "versions": len(V),
                        "compileSeconds": build,
                        "seconds": time.perf_counter() - start,
                        "fitError": (p[list(d)] != list(d.values())).mean(),
                        "changed": (p[pool] != orig[pool]).mean(),
                        "fidelity": (p[pool] == teacher[pool]).mean(),
                    }
                )
        np.savez(path / "outputs.npz", **outputs)
    save("synthesis", records)


if __name__ == "__main__":
    main()
