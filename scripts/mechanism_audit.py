from itertools import product
from pathlib import Path

import iteration_audit
import numpy as np
import torch
from iteration_audit import read, save
from mechanism import ARCHS, ROOT, SEEDS, inputs
from value_study import deep

from reasonforge.core import bits, digest, environment
from reasonforge.discovery.search import edits
from reasonforge.memory import atomic
from reasonforge.training import network, quantize

OUT = Path("results/mechanism")


def signed_test(d):
    # Exact sign randomization, with paired seeds as blocks.
    values = np.array([0.0])
    for v in d:
        if v != 0:
            values = np.concatenate([values + v, values - v])
    return float((np.abs(values) >= abs(np.sum(d)) - 1e-10).mean())


def inference(d):
    d = np.asarray(d, float)
    n = len(d)
    idx = (
        np.array(list(product(range(5), repeat=5)))
        if n == 5
        else np.random.default_rng(390).integers(n, size=(50000, n))
    )
    lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
    return {
        "n": n,
        "effect": float(d.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "positive": int((d > 0).sum()),
        "negative": int((d < 0).sum()),
        "p": signed_test(d),
    }


def evaluate(net, x, file):
    net.load_state_dict(torch.load(file, weights_only=True))
    # Second implementation of the deployed forward pass using Torch integers.
    z = torch.tensor(x)
    layers = quantize(net)
    for i, (w, b) in enumerate(layers):
        z = z @ torch.tensor(w.T.copy()) + torch.tensor(b) * (256**i)
        if i < len(layers) - 1:
            z = z.relu()
    return z.argmax(1).numpy()


def metrics(p, q, y, dev, aligned, shift, examples):
    old = p == y
    new = q == y
    ids = np.flatnonzero(dev[:256])
    fiber = q.reshape(64, 256)[:, ids]
    freq = fiber.mean(0)
    return {
        "shift": float(new[shift].mean()),
        "iid": float(new[aligned].mean()),
        "accuracy": float(new[dev].mean()),
        "lost": int((dev & old & ~new).sum()),
        "gain": int((dev & ~old & new).sum()),
        "shift_lost": int((shift & old & ~new).sum()),
        "shift_gain": int((shift & ~old & new).sum()),
        "shift_n": int(shift.sum()),
        "changed": int((dev & (p != q)).sum()),
        "nuisance": float(np.mean(2 * freq * (1 - freq))),
        "inconsistent": int(((freq > 0) & (freq < 1)).sum()),
        "fixed": int(new[examples].sum()),
        "examples": len(examples),
    }


def discovery(data, net, x, y, p, perm, centers):
    masks = edits(14, 3)
    decode = bits(14)[masks][:, np.argsort(perm)] @ (1 << np.arange(14))
    sizes = np.array([int(m).bit_count() for m in masks])
    pool: list[int] = []
    pairs = data["pairs"]
    for j, u, v, m, n in pairs:
        assert u % 256 == v % 256 == j % 256 and y[j] == p[j] and p[u] == p[v] != p[j]
        assert m.bit_count() == n.bit_count()
        for target, mask, expect in [(u, m, True), (v, n, False)]:
            assert (x[j] ^ x[target]) @ (1 << np.arange(14)) == mask
            assert (
                bool(np.sum((p[decode ^ j] != p[j]) & ((masks & mask) == masks)) == 1)
                == expect
            )
    for col in (0, 3, 4):
        assert len({(r[col] % 256 if col == 0 else r[col]) for r in pairs}) == len(
            pairs
        )
    assert all(
        (a[3] ^ b[3]).bit_count() == (a[4] ^ b[4]).bit_count()
        for a in pairs
        for b in pairs
    )
    for j, row in zip(centers, data["proposals"], strict=True):
        assert row["source"] == j
        ids = j ^ decode
        flips = p[ids] != p[j]
        valid = ids % 256 == j % 256
        bad = masks[flips]
        minimal = np.array(
            [k for k in np.flatnonzero(flips) if ((bad & masks[k]) == bad).sum() == 1],
            int,
        )
        if len(minimal):
            assert row["minimal"] in ids[minimal] and p[row["matched"]] != p[j]
            assert (int(j) ^ row["minimal"]).bit_count() == (
                int(j) ^ row["matched"]
            ).bit_count()
            assert np.isclose(valid[minimal].mean(), row["expected"])
            assert np.isclose(
                np.mean([valid[flips & (sizes == sizes[k])].mean() for k in minimal]),
                row["reference"],
            )
        else:
            assert row["minimal"] is None and row["matched"] is None
        assert set(row["trials"]) <= set(ids[minimal]) and len(
            set(row["trials"])
        ) == min(4, len(minimal))
        pool.extend(v for v in row["trials"] if v % 256 == j % 256)
    return {
        "pool": pool,
        "continued": [],
        "minimal": [a[1] for a in pairs],
        "nonminimal": [a[2] for a in pairs],
    }


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    anchors = []
    elapsed = 0.0
    for seed in SEEDS:
        folder = ROOT / str(seed)
        x, y, codes, split, tr, perm = inputs(seed)
        a = np.load(folder / "inputs.npz")
        assert np.array_equal(a["train"], tr) and np.array_equal(a["perm"], perm)
        assert (split[tr] == "train").all() and (split[a["eligible"]] == "repair").all()
        dev = split == "dev"
        aligned = dev & (codes == y[:, None]).all(1)
        shift = dev & (codes != y[:, None]).all(1)
        record = read(folder / "done.json")
        elapsed += record["seconds"]
        for arch in ARCHS:
            base = {"arch": arch, "seed": seed}
            data = record[arch]
            path = folder / arch
            net = network(14, seed) if arch == "original" else deep(seed)
            p = evaluate(net, x, path / "parent.pt")
            sets = discovery(data, net, x, y, p, perm, a["centers"])
            for r in data["proposals"]:
                anchor = {**base, **{k: v for k, v in r.items() if k != "trials"}}
                for key in ("minimal", "matched"):
                    anchor[key + "_hit"] = int(
                        r[key] is not None and r[key] % 256 == r["source"] % 256
                    )
                anchors.append(anchor)
            for trial in data["trials"]:
                method = trial["label"]
                examples = trial["examples"]
                assert sets[method.split("_")[0]] == examples
                q = evaluate(net, x, path / (method + ".pt"))
                rows.append(
                    {
                        **base,
                        "method": method,
                        "pairs": len(data["pairs"]),
                        "eligible": len(a["eligible"]),
                        "overlap": len(data["overlap"]),
                        "set_hash": digest(examples),
                        "parent_shift": float((p[shift] == y[shift]).mean()),
                        **metrics(p, q, y, dev, aligned, shift, examples),
                    }
                )
        print(seed, flush=True)
    tests = []
    for arch in ARCHS:

        def add(name, metric, d, arch=arch):
            tests.append(
                {"arch": arch, "contrast": name, "metric": metric, **inference(d)}
            )

        for m, b in [("expected", "reference"), ("minimal_hit", "matched_hit")]:
            add(
                "discovery",
                m,
                [
                    sum(
                        r[m] - r[b]
                        for r in anchors
                        if r["seed"] == s and r["arch"] == arch
                    )
                    for s in SEEDS
                ],
            )
        relevant = [r for r in rows if r["arch"] == arch]
        for u, v in [
            ("minimal_mean", "nonminimal_mean"),
            ("minimal_preserve", "nonminimal_preserve"),
            ("pool_mean", "continued_mean"),
            ("pool_preserve", "pool_mean"),
            ("pool_center", "pool_mean"),
            ("pool_margin", "pool_mean"),
            ("pool_preserve", "pool_margin"),
        ]:
            for k in (
                "shift",
                "iid",
                "accuracy",
                "lost",
                "gain",
                "shift_lost",
                "shift_gain",
                "changed",
                "nuisance",
                "fixed",
            ):
                if k == "fixed" and v == "continued_mean":
                    continue
                d = {
                    m: np.array([r[k] for r in relevant if r["method"] == m])
                    for m in [u, v]
                }
                add(u + " minus " + v, k, d[u] - d[v])
        old = []
        for seed in (11, 23, 37, 53, 71):
            r = read(f"artifacts/minimal_v7/{arch}_{seed}/done.json")
            flags = {
                k: np.array([int(v["valid"] and v["flip"]) for v in r["events"][k]])
                for k in ["minimal", "matched"]
            }
            rec = {
                v["objective"]: v for v in r["rows"] if v["method"] == "alternatives"
            }
            diff = flags["minimal"] - flags["matched"]
            old.append(
                [
                    int(diff.sum()),
                    rec["preserve"]["shift"] - rec["mean"]["shift"],
                    int((diff > 0).sum()),
                    int((diff < 0).sum()),
                ]
            )
        add("historical", "minimal_hit", np.array(old)[:, 0])
        tests[-1].update(
            {"wins": sum(v[2] for v in old), "losses": sum(v[3] for v in old)}
        )
        add("historical", "preservation_shift", np.array(old)[:, 1])
    primary = sorted(
        [
            r
            for r in tests
            if r["arch"] == "deep"
            and (
                r["metric"] == "expected"
                or (
                    r["metric"] == "shift"
                    and r["contrast"] == "pool_preserve minus pool_mean"
                )
            )
        ],
        key=lambda r: r["p"],
    )
    assert len(primary) == 2
    primary[0]["holm"] = min(1, 2 * primary[0]["p"])
    primary[1]["holm"] = max(primary[0]["holm"], primary[1]["p"])
    iteration_audit.OUT = OUT
    for name, values in [("anchors", anchors), ("branches", rows), ("paired", tests)]:
        save(name, values)
    atomic(OUT / "environment.json", {**environment(), "fit_seconds": elapsed})
    atomic(
        OUT / "hashes.json",
        {
            str(f): digest(f.read_bytes())
            for f in ROOT.rglob("*")
            if f.suffix in (".pt", ".json", ".npz")
        },
    )


if __name__ == "__main__":
    main()
