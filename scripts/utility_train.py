"""Development only, then freeze parent rankings and all transfer interventions."""

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch
from acquire import fit
from iteration_audit import read

from reasonforge.core import digest, environment
from reasonforge.integration import utility as u
from reasonforge.memory import atomic, lock
from reasonforge.solver import exact
from reasonforge.training import checkpoint, quantize

ROOT = Path("artifacts/utility_v9")
OUT = Path("results/utility")
SEEDS = {"development": range(201, 213), "transfer": range(401, 421)}
ARCHS = ("original", "deep")


def model(arch, seed):
    torch.manual_seed(seed)
    widths = [16] + ({"original": [32, 16], "deep": [64, 32, 16]}[arch]) + [2]
    layers: list[torch.nn.Module] = []
    for left, right in itertools.pairwise(widths):
        layers.append(torch.nn.Linear(left, right))
        if right != 2:
            layers.append(torch.nn.ReLU())
    return torch.nn.Sequential(*layers)


def development_score(net, perm):
    ids = u.expand(u.partition("development")[2])
    err = u.disagreement(ids)
    weight = 0.8 * np.prod(np.where(err, 0.55, 0.45), axis=1) + 0.2 * (~err.any(1))
    p = exact(u.inputs(ids, perm), quantize(net)).argmax(1)
    return float(np.average(p == u.labels(ids), weights=weight))


def trial(stage, seed, out, coef):
    start = time.monotonic()
    perm, draws, anchors = u.design(stage, seed)
    nets = {}
    ok = np.ones(len(anchors), bool)
    logs = {}
    for arch in ARCHS:
        path = out / arch
        path.mkdir(exist_ok=True)
        net = model(arch, seed)
        curve = fit(
            net,
            torch.Tensor(u.inputs(draws, perm)),
            torch.tensor(u.labels(draws)),
            np.arange(len(draws)),
            [],
            seed,
            300,
        )
        checkpoint(net, path / "parent.pt")
        nets[arch] = net
        ok &= exact(u.inputs(anchors, perm), quantize(net)).argmax(1) == u.labels(
            anchors
        )
        logs[arch] = {"training": curve}
    anchors = anchors[ok]
    centers = anchors[np.sort(np.unique(anchors % 1024, return_index=True)[1])[:24]]
    np.savez_compressed(out / "inputs.npz", perm=perm, centers=centers, draws=draws)
    train, repair, _ = u.partition(stage)
    for i, arch in enumerate(ARCHS):
        path = out / arch
        net = nets[arch]
        log = logs[arch]
        clock = time.monotonic()
        events, queries = u.acquire(net, perm, centers, np.r_[train, repair], seed)
        c = u.pool(events)
        x = u.features(net, perm, draws, c, i)
        log.update(
            events=events,
            queries=queries,
            features=x.tolist(),
            acquisition_seconds=time.monotonic() - clock,
        )
        engine = u.Repair(net, perm, draws, c, seed)
        jobs = []
        if stage == "development":
            choices: dict[str, list[int]] = {"continued": []}
            choices.update({f"single_{j}": [j] for j in range(len(c))})
        else:
            scores = u.center(x) @ coef
            log["scores"] = scores.tolist()
            choices = {k: v.tolist() for k, v in u.policies(c, scores, seed).items()}
            atomic(
                path / "selection.json",
                {
                    "choices": choices,
                    "scores": log["scores"],
                    "candidates": c.tolist(),
                    "parent": digest((path / "parent.pt").read_bytes()),
                },
            )
        for key, idx in choices.items():
            tick = time.monotonic()
            repaired, trace = engine.fit(idx)
            file = path / (key + ".pt")
            checkpoint(repaired, file)
            job = {
                "name": key,
                "sha": digest(file.read_bytes()),
                "seconds": time.monotonic() - tick,
                "curve": trace,
            }
            if stage == "development":
                job["score"] = development_score(repaired, perm)
            jobs.append(job)
        log["jobs"] = jobs
    atomic(
        out / "done.json",
        {
            "seed": seed,
            "stage": stage,
            "logs": logs,
            "seconds": time.monotonic() - start,
        },
    )
    print(stage, seed, time.monotonic() - start, flush=True)


def manifest(root):
    return {
        str(f): digest(f.read_bytes())
        for f in root.rglob("*")
        if f.suffix in (".pt", ".npz", ".json")
    }


def verify(files):
    for k, h in files.items():
        if digest(Path(k).read_bytes()) != h:
            raise ValueError(k)


def main(stage):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True, parents=True)
    with lock(ROOT):
        frozen = OUT / "selector.json"
        seal = OUT / "transfer.json"
        root = ROOT / stage
        coef = None
        if stage == "development":
            if frozen.exists() or (ROOT / "transfer").exists():
                raise FileExistsError("development frozen")
        elif stage == "transfer":
            if seal.exists():
                raise FileExistsError("transfer frozen")
            data = read(frozen)
            verify(data["sources"])
            verify(data["artifacts"])
            coef = np.array(data["coef"])
        else:
            raise ValueError(stage)
        for seed in SEEDS[stage]:
            out = root / str(seed)
            if (out / "done.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            trial(stage, seed, out, coef)
        if stage == "development":
            blocks = []
            for seed in SEEDS[stage]:
                for log in read(root / str(seed) / "done.json")["logs"].values():
                    values = np.array([job["score"] for job in log["jobs"]])
                    blocks.append((np.array(log["features"]), values[1:] - values[0]))
            sources = [
                "scripts/utility_train.py",
                "src/reasonforge/integration/utility.py",
                "docs/decisions/042-prospective.md",
                "scripts/acquire.py",
                "src/reasonforge/discovery/search.py",
                "src/reasonforge/solver.py",
                "src/reasonforge/training.py",
            ]
            atomic(
                frozen,
                {
                    "features": list(u.FEATURES),
                    "coef": u.ridge(blocks).tolist(),
                    "sources": {f: digest(Path(f).read_bytes()) for f in sources},
                    "artifacts": manifest(root),
                    "environment": environment(),
                },
            )
        else:
            atomic(
                seal,
                {"selector": digest(frozen.read_bytes()), "artifacts": manifest(root)},
            )


if __name__ == "__main__":
    main(sys.argv[1])
