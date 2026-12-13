"""Assessment only. Require both pre-evaluation manifests, then freeze primary scores."""

from pathlib import Path

import iteration_audit
import numpy as np
import torch
from iteration_audit import read, save
from mechanism_audit import evaluate, inference
from utility_train import ARCHS, OUT, ROOT, SEEDS, model
from utility_verify import check_seal, independent_truth

from reasonforge.core import digest
from reasonforge.integration import utility as u
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import quantize

METHODS = ("all", "random", "minimal", "learned", "continued")
CONTROLS = METHODS[:3]


def assessment():
    sources = u.partition("transfer")[2]
    ids = u.expand(sources)
    e = u.disagreement(ids)
    first = np.where(ids & 64, 35, 95)
    rates = np.stack([first, 130 - first], axis=1)
    w = np.stack(
        [
            1500 * (~e.any(1)) + 8500 * e.all(1),
            np.prod(np.where(e, rates, 100 - rates), axis=1),
            10000 * (~e.any(1)),
        ]
    )
    assert np.all(w.reshape(3, len(sources), 64).sum(2) == 160000)
    return ids, w


def source_scores(ok, w):
    return (w * ok).reshape(3, -1, 64).sum(2) / 160000


def verify_weighting(ids, ok, scores):
    # Re-evaluate via four majority-code cells for each original source.
    truth = independent_truth(ids)
    cell = np.array([int(i >> 10 & 7).bit_count() >= 2 for i in ids]) != truth
    second = np.array([int(i >> 13 & 7).bit_count() >= 2 for i in ids]) != truth
    code = (cell.astype(int) + 2 * second).reshape(-1, 64)
    rate = np.stack([(ok.reshape(-1, 64) * (code == i)).sum(1) / 16 for i in range(4)])
    a = np.where(ids[::64] & 64, 0.35, 0.95)
    b = np.where(ids[::64] & 64, 0.95, 0.35)
    expected = np.stack(
        [
            0.15 * rate[0] + 0.85 * rate[3],
            (1 - a) * (1 - b) * rate[0]
            + a * (1 - b) * rate[1]
            + (1 - a) * b * rate[2]
            + a * b * rate[3],
            rate[0],
        ]
    )
    assert np.allclose(expected, scores, rtol=0, atol=1e-12)


def crossed(matrix):
    # Resample a rectangle of seed and source blocks, sharing draws across arms.
    rng = np.random.default_rng(4203)
    n, m = matrix.shape
    a = rng.multinomial(n, np.ones(n) / n, size=5000) / n
    b = rng.multinomial(m, np.ones(m) / m, size=5000) / m
    return np.quantile(((a @ matrix) * b).sum(1), [0.025, 0.975]).tolist()


def holm(tests):
    ordered = sorted(tests, key=lambda t: t["p"])
    previous = 0.0
    for k, row in enumerate(ordered):
        previous = max(previous, min(1.0, row["p"] * (len(tests) - k)))
        row["holm"] = previous
    return all(r["holm"] < 0.05 and r["effect"] > 0 for r in tests)


def main():
    check_seal("transfer")
    assert read(OUT / "transfer_audit.json")["seal"] == digest(
        (OUT / "transfer.json").read_bytes()
    )
    if (OUT / "primary.json").exists():
        raise FileExistsError("primary already scored")
    ids, w = assessment()
    y = independent_truth(ids)
    assert np.array_equal(y, u.labels(ids))
    rows = []
    sources = []
    paired: dict[str, list[np.ndarray]] = {m: [] for m in METHODS}
    for seed in SEEDS["transfer"]:
        folder = ROOT / "transfer" / str(seed)
        logs = read(folder / "done.json")["logs"]
        perm = np.load(folder / "inputs.npz")["perm"]
        x = u.inputs(ids, perm)
        for arch in ARCHS:
            path = folder / arch
            log = logs[arch]
            plan = read(path / "selection.json")
            net = model(arch, seed)
            c = u.pool(log["events"])
            for arm in ("parent", *METHODS):
                file = path / f"{arm}.pt"
                pred = evaluate(net, x, file)
                deployed = quantize(net)
                assert np.array_equal(pred, exact(x, deployed).argmax(1))
                ok = pred == y
                scores = source_scores(ok, w)
                verify_weighting(ids, ok, scores)
                if arm == "parent":
                    old = ok
                else:
                    paired[arm].append(scores[:2].mean(0))
                avg = scores.mean(1)
                selected = plan["choices"].get(arm, [])
                corrected = exact(u.inputs(c[:, 1], perm), deployed).argmax(
                    1
                ) == u.labels(c[:, 1])
                jobtime = sum(r["seconds"] for r in log["jobs"] if r["name"] == arm)
                rows.append(
                    {
                        "seed": seed,
                        "arch": arch,
                        "method": arm,
                        "primary": float(avg[:2].mean()),
                        "correlated": avg[0],
                        "asymmetric": avg[1],
                        "aligned": avg[2],
                        "worst": min(avg[:2]),
                        "lost": source_scores(old & ~ok, w)[:2].mean(),
                        "gain": source_scores(~old & ok, w)[:2].mean(),
                        "aligned_lost": source_scores(old & ~ok, w)[2].mean(),
                        "selected": len(selected),
                        "pool": len(c),
                        "minimal": int(c[:, 2].sum()),
                        "selected_fixed": int(corrected[selected].sum()),
                        "all_fixed": int(corrected.sum()),
                        "queries": log["queries"],
                        "attempts": len(log["events"]),
                        "shared_seconds": log["acquisition_seconds"],
                        "fit_seconds": jobtime,
                    }
                )
                sources.append(scores)
    tests = []
    for method in CONTROLS:
        matrix = (
            (np.array(paired["learned"]) - paired[method])
            .reshape(len(SEEDS["transfer"]), 2, -1)
            .mean(1)
        )
        stats = inference(matrix.mean(1))
        tests.append({"control": method, "crossed": crossed(matrix), **stats})
    success = holm(tests)
    iteration_audit.OUT = OUT
    save("policies", rows)
    np.savez_compressed(
        OUT / "by_source.npz", scores=np.stack(sources), sources=ids[::64] % 1024
    )
    atomic(
        OUT / "primary.json",
        {
            "success": success,
            "tests": tests,
            "transfer": digest((OUT / "transfer.json").read_bytes()),
            "scores": digest((OUT / "policies.csv").read_bytes()),
            "per_source": digest((OUT / "by_source.npz").read_bytes()),
            "script": digest(Path(__file__).read_bytes()),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    with lock(ROOT):
        main()
