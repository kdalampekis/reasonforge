"""Post-primary singleton measurements. Never refit or change a selection."""

import csv
import time

import iteration_audit
import numpy as np
import torch
from iteration_audit import read, save
from mechanism_audit import evaluate
from scipy.stats import rankdata
from utility_score import CONTROLS, assessment, source_scores
from utility_train import ARCHS, OUT, ROOT, SEEDS, manifest, model
from utility_verify import check_seal

from reasonforge.core import digest
from reasonforge.integration import utility as u
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, quantize


def main():
    check_seal("transfer")
    primary = read(OUT / "primary.json")
    for key, name in [
        ("transfer", "transfer.json"),
        ("scores", "policies.csv"),
        ("per_source", "by_source.npz"),
    ]:
        assert primary[key] == digest((OUT / name).read_bytes())
    with (OUT / "policies.csv").open() as f:
        base = {
            (int(r["seed"]), r["arch"]): float(r["primary"])
            for r in csv.DictReader(f)
            if r["method"] == "continued"
        }
    ids, w = assessment()
    rows = []
    summaries = []
    root = ROOT / "diagnostics"
    if (OUT / "diagnostic_hashes.json").exists():
        raise FileExistsError("diagnostics sealed")
    for seed in SEEDS["transfer"]:
        folder = ROOT / "transfer" / str(seed)
        with np.load(folder / "inputs.npz") as data:
            perm, draws = data["perm"], data["draws"]
        x = u.inputs(ids, perm)
        for arch in ARCHS:
            dest = root / str(seed) / arch
            dest.mkdir(parents=True, exist_ok=True)
            path = folder / arch
            plan = read(path / "selection.json")
            c = np.asarray(plan["candidates"], int).reshape(-1, 3)
            net = model(arch, seed)
            net.load_state_dict(torch.load(path / "parent.pt", weights_only=True))
            engine = u.Repair(net, perm, draws, c, seed)
            done = dest / "done.json"
            if not done.exists():
                start = time.monotonic()
                jobs = []
                for j in range(len(c)):
                    child, curve = engine.fit([j])
                    file = dest / f"{j}.pt"
                    checkpoint(child, file)
                    p = exact(x, quantize(child)).argmax(1)
                    assert np.array_equal(p, evaluate(child, x, file))
                    scores = source_scores(p == u.labels(ids), w)
                    jobs.append(
                        {
                            "accuracy": float(scores[:2].mean()),
                            "curve": curve,
                            "sha": digest(file.read_bytes()),
                        }
                    )
                atomic(done, {"jobs": jobs, "seconds": time.monotonic() - start})
            log = read(done)
            jobs = log["jobs"]
            assert len(jobs) == len(c)
            y = np.array([job["accuracy"] for job in jobs]) - base[seed, arch]
            pred = np.array(plan["scores"])
            for j, (anchor, edit, mini) in enumerate(c):
                assert jobs[j]["sha"] == digest((dest / f"{j}.pt").read_bytes())
                rows.append(
                    {
                        "seed": seed,
                        "arch": arch,
                        "index": j,
                        "anchor": anchor,
                        "edit": edit,
                        "minimal": mini,
                        "predicted": pred[j],
                        "utility": y[j],
                    }
                )
            summary = {
                "seed": seed,
                "arch": arch,
                "n": len(y),
                "seconds": log["seconds"],
                "pred_duplicates": len(y) - len(set(pred)),
                "utility_duplicates": len(y) - len(set(y)),
            }
            if len(set(pred)) > 1 and len(set(y)) > 1:
                summary["rho"] = np.corrcoef(rankdata(pred), rankdata(y))[0, 1]
            else:
                summary["rho"] = ""
            for method in (*CONTROLS, "learned"):
                selected = plan["choices"][method]
                summary[method] = y[selected].mean() if selected else ""
            summaries.append(summary)
        print(seed, flush=True)
    iteration_audit.OUT = OUT
    save("singletons", rows)
    save("diagnostics", summaries)
    atomic(OUT / "diagnostic_hashes.json", manifest(root))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with lock(ROOT):
        main()
