import json
import tarfile
from pathlib import Path

import iteration_audit as audit
import numpy as np
import torch
from adaptation import CELLS, remember
from blind_panel import NAMES
from iteration_audit import embed_linear, read, save, source_ci
from local_science import acquire
from PIL import Image
from vision_probe import embed
from vision_train import ROOT, SEEDS, TASKS, dataset, model

from reasonforge.core import digest, environment
from reasonforge.lab.operators import checked_summary
from reasonforge.memory import atomic

OUT = Path("results/depth")


def trimaps(rep):
    lines = Path("data/pets/raw/annotations/trainval.txt").read_text().splitlines()
    names = [line.split()[0] for line in lines if line and not line.startswith("#")]
    required = {"annotations/trimaps/" + names[i] + ".png": i for i in rep}
    result = {}
    file = Path("data/downloads/annotations.tar.gz")
    assert (
        digest(file.read_bytes())
        == read("results/integration/pets.json")["archives"][file.name]["sha256"]
    )
    with tarfile.open(file) as archive:
        for f in archive:
            if f.name in required:
                s = archive.extractfile(f)
                assert s
                with Image.open(s) as im:
                    result[required[f.name]] = np.array(
                        im.resize((32, 32), Image.Resampling.NEAREST)
                    )
    assert len(result) == len(rep)
    return result


def check_cube(a, cert):
    m = np.arange(256)
    flips = a["cube"] != a["cube"][:, 0, None]
    weights = np.array([9 ** (8 - i.bit_count()) for i in range(256)])
    legal = (m[:, None] & m) == 0
    counts = legal @ weights
    mass = (flips * weights) @ legal.T
    sizes = np.array([i.bit_count() for i in range(256)])
    for i, c in enumerate(cert):
        minimal = [int(j) for j in m[flips[i]] if flips[i, (m & j) == m].sum() == 1]
        assert set(minimal) == set(c["minima"])
        k = c["keep"]
        assert mass[i, k] == 0 and all(
            mass[i, k ^ (1 << t)] > 0 for t in range(8) if k >> t & 1
        )
        l = sum(1 << t for t in c["prob"]["fixed"])
        assert (
            mass[i, l] * 20 <= counts[l]
            and sizes[l] == sizes[mass[i] * 20 <= counts].min()
        )
    return {
        "flippable": float(flips.any(1).mean()),
        "missed_single": float(
            (flips.any(1) & ~flips[:, 1 << np.arange(8)].any(1)).mean()
        ),
        "logical_size": float(np.mean([c["keep"].bit_count() for c in cert])),
        "prob_size": float(np.mean([len(c["prob"]["fixed"]) for c in cert])),
        "flip_mass": float(np.mean(mass[:, 0] / 10**8)),
    }


def vision():
    rows = []
    probes = []
    for task in TASKS:
        x, y, (_, rep, dev), g = dataset(task)
        gt = trimaps(rep) if task == "pets" else {}
        labels = y[dev].numpy()
        group = 2 * labels + g[dev] if task == "waterbirds" else labels
        outcomes: dict = {}
        for seed in SEEDS:
            name = f"{task}_{seed}"
            root = Path("artifacts/panel_v7") / name
            d = read(root / "done.json")
            a = np.load(root / "evidence.npz")
            assert np.isin(a["ids"], rep).all() and len(np.unique(a["ids"])) == 512
            net = model(task)
            net.load_state_dict(torch.load(ROOT / name / "base.pt", weights_only=True))
            net.eval()
            h = embed(net[:-1], x[dev])
            base = {"task": task, "seed": seed}
            for r in d["rows"]:
                method = r["method"]
                pred = embed_linear(
                    h, torch.load(root / f"{method}.pt", weights_only=True)
                )
                assert np.array_equal(pred, a[method])
                ok = pred == labels
                outcomes.setdefault(method, []).append(ok)
                assert [float(ok[group == j].mean()) for j in np.unique(group)] == r[
                    "groups"
                ]
                rows.append({**base, **{k: v for k, v in r.items() if k != "groups"}})
            stat = {
                **base,
                **check_cube(a, d["cert"]),
                "selected": d["selected"],
                "seconds": d["seconds"],
            }
            if gt:
                masks = np.stack([gt[j] for j in a["ids"]])
                center = np.zeros_like(a["mask"])
                center[:, 8:24, 8:24] = True
                for k, p in [("iou", a["mask"]), ("center", center)]:
                    stat[k] = float(
                        np.mean(
                            ((masks == 1) & p).sum((1, 2))
                            / (((masks == 1) | p) & (masks != 3)).sum((1, 2))
                        )
                    )
            wrong = a["wrong"][256:]
            for i, n in enumerate(NAMES):
                stat[n] = float(a["flags"][256:, i].mean())
            for key, scores in [
                ("selected", a["scores"][256:, NAMES.index(d["selected"])]),
                ("posterior", a["rate"][256:]),
                ("displacement", a["drift"][256:].max(1)),
            ]:
                top = np.argsort(-scores, kind="stable")[:64]
                stat[key + "_errors"] = int(wrong[top].sum())
            stat["random_expected"] = float(wrong.mean() * 64)
            probes.append(stat)
            print(name, flush=True)
        if task == "waterbirds":
            atomic(OUT / "waterbirds_ci.json", source_ci(outcomes, group))
    save("vision", rows)
    save("masks", probes)


def agents():
    rows = []
    for cell in CELLS:
        for arm in ["heuristic", "random", "single"] + (
            ["team", "memory"] if cell == "000" else []
        ):
            history: list = []
            for seed in SEEDS:
                root = Path("artifacts/adapt_v7") / cell / arm / str(seed)
                r = read(root / "record.json")
                assert r["ranking"] == checked_summary(
                    root / "lab/summary.json"
                ).model_dump(mode="json")
                assert r["calls"] == 18
                inputs = outputs = 0
                if arm in ["single", "team", "memory"]:
                    for i in range(1, 10):
                        packet = json.loads(read(root / f"request_{i}.json")["prompt"])
                        response = read(root / f"response_{i}.json")
                        inputs += response["prompt_eval_count"]
                        outputs += response["eval_count"]
                        action = json.loads(response["response"])["action"]
                        assert action in packet["choices"]
                        assert packet["history"] == (
                            history[-3:] if arm == "memory" else []
                        )
                        if i < 3:
                            assert action == r["rounds"][i - 1]["action"]
                        if i == 2:
                            assert packet["evidence"]["observed"] == r["rounds"][:1]
                history.append(remember(r))
                a, b = r["rounds"]
                for i, step in enumerate([a, b]):
                    tool, gate = step["action"].split("_")
                    batch = acquire(seed, tool, gate == "filter")
                    if not i:
                        assert sum(v[-1] for v in batch[8:]) == r["repeat"]
                    assert batch[i * 8 : i * 8 + 8] == r["events"][i * 8 : i * 8 + 8]
                rows.append(
                    {
                        "cell": cell,
                        "arm": arm,
                        "seed": seed,
                        "first": a["action"],
                        "second": b["action"],
                        "hits": a["hits"] + b["hits"],
                        "change": b["hits"] - r["repeat"],
                        "diagnostic": sum(r["diagnostic"]) + r["correct"],
                        "accepted": int(r["ranking"]["selected"] is not None),
                        "selected": r["ranking"]["selected"],
                        "seconds": r["elapsed"],
                        "input": inputs,
                        "output": outputs,
                    }
                )
    save("adaptation", rows)


if __name__ == "__main__":
    audit.OUT = OUT
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    agents()
    vision()
    hashes = {
        str(f): digest(f.read_bytes())
        for root in ["adapt", "panel", "minimal"]
        for f in Path("artifacts/" + root + "_v7").rglob("*")
        if f.suffix in {".json", ".jsonl", ".pt", ".npz", ".db"}
    }
    atomic(OUT / "hashes.json", hashes)
    atomic(OUT / "environment.json", environment())
