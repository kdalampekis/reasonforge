import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from fetch_idx import read
from images import model, paint, scores
from torch.nn import functional as F

from reasonforge.core import digest, environment
from reasonforge.memory import atomic, lock
from reasonforge.regions.cube import interaction, regions
from reasonforge.training import checkpoint


def trial(
    src: Path, out: Path, raw: np.ndarray, y: np.ndarray, controls: bool = False
) -> None:
    prior = Path("artifacts/patch_v2") / src.name
    a = json.loads((prior / "done.json").read_text())
    d = json.loads((src / "done.json").read_text())
    seed = a["seed"]
    parent = model("cnn")
    assert digest((src / "base.pt").read_bytes()) == a["parent"] == d["rows"][0]["sha"]
    parent.load_state_dict(torch.load(src / "base.pt", weights_only=True))

    def batch(part):
        ids = d["sources"][part]
        return F.pad(torch.Tensor(raw[ids][:, None]) / 255, (2, 2, 2, 2)), torch.tensor(
            y[ids], dtype=torch.long
        )

    x, t = batch("train")
    x = paint(x, torch.tensor(d["train_codes"]))
    u, v = batch("repair")
    z, b = batch("dev")
    q = np.load(prior / "audit.npz")["numerators"]
    chosen = a["selected"]
    ids = [i for i, _ in chosen]
    assert a["sources"] == [d["sources"]["repair"][i] for i in ids]
    masks = regions(q, chosen, v.numpy(), seed)
    cube = torch.stack([paint(u[ids], torch.full((len(ids),), k)) for k in range(8)], 1)
    assert torch.equal(
        cube[:, :, :, 2:-2, 2:-2],
        u[ids, None, :, 2:-2, 2:-2].expand_as(cube[:, :, :, 2:-2, 2:-2]),
    )
    labels = v[ids]
    old = np.load(src / "base.npy")
    rows = []
    for name in (
        ["random8", "approx8", "oracle8", "uniform8"]
        if controls
        else [*masks, "cycle", "worst", "uniform", "mixed", "failure8", "mean8"]
    ):
        n = 8 if name.endswith("8") else len(ids)
        key = name.rstrip("8")
        mask = masks.get(key, masks["oracle" if key == "uniform" else "mean"])[:n]
        net = copy.deepcopy(parent)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.0001)
        gen = torch.Generator().manual_seed(seed + 91)
        rng = np.random.default_rng(seed)
        visits = np.zeros((n, 8), int)
        curve = []
        tick = time.perf_counter()
        for _ in range(2):
            for idx in torch.randperm(len(x), generator=gen).split(128):
                draw = torch.randint(n, (32,), generator=gen)
                h = net(torch.cat([x[idx[32:]], cube[draw].flatten(0, 1)]))
                base = h[:-256]
                logits = h[-256:].reshape(32, 8, 10)
                target = labels[draw]
                ref = logits[torch.arange(32), 7 * (target % 2)]
                ce = F.cross_entropy(
                    logits.transpose(1, 2),
                    target[:, None].expand(-1, 8),
                    reduction="none",
                )
                w = mask[draw].float()
                if key == "worst":
                    w = F.one_hot(
                        ce.masked_fill(w == 0, -torch.inf).argmax(1), 8
                    ).float()
                if key in ("cycle", "uniform"):
                    w.zero_()
                    for j, i in enumerate(draw.tolist()):
                        codes = np.flatnonzero(mask[i].numpy())
                        k = (
                            rng.choice(codes)
                            if key == "uniform"
                            else codes[visits[i].sum() % len(codes)]
                        )
                        visits[i, k] += 1
                        w[j, k] = 1
                else:
                    np.add.at(visits, draw.numpy(), w.numpy().astype(int))
                w = w / w.sum(1, keepdim=True)
                loss = (
                    F.cross_entropy(base, t[idx[32:]], reduction="sum") + (ce * w).sum()
                ) / len(idx) + (((logits - ref[:, None]) ** 2).mean(2) * w).sum() / 32
                if key == "mixed":
                    loss = loss + 0.1 * interaction(logits)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), float("inf"), error_if_nonfinite=True
                )
                opt.step()
                curve.append(loss.item())
        elapsed = time.perf_counter() - tick
        path = out / f"{name}.pt"
        checkpoint(net, path)
        pred = np.stack(
            [
                scores(net, paint(z, torch.full_like(b, k))).argmax(1).numpy()
                for k in range(8)
            ]
        )
        fixed = (
            scores(net, cube[:n].flatten(0, 1)).argmax(1).reshape(n, 8)
            == labels[:n, None]
        )
        covered = (visits > 0) & masks["mean"][:n].numpy()
        np.savez_compressed(
            out / f"{name}.npz",
            pred=pred,
            visits=visits,
            fixed=fixed.numpy(),
            region=masks["mean"][:n].numpy(),
        )
        row = {
            "method": name,
            "n": n,
            "curve": curve,
            "seconds": elapsed,
            "sha": digest(path.read_bytes()),
            "drift": float((pred != old).mean()),
            "robust": float((pred == b.numpy()).all(0).mean()),
            "lost": int(((old == b.numpy()).all(0) & (pred != b.numpy()).any(0)).sum()),
            "coverage": float(covered.sum() / int(masks["mean"][:n].sum())),
            "repaired": float((fixed | ~masks["mean"][:n]).all(1).float().mean()),
        }
        for k, c in [
            ("iid", d["iid"]),
            ("independent", d["independent"]),
            ("reverse", 7 * (1 - b.numpy() % 2)),
        ]:
            row[k] = float((pred[c, np.arange(len(b))] == b.numpy()).mean())
        rows.append(row)
        print(src.name, name, row["reverse"], flush=True)
    atomic(
        out / "done.json",
        {
            "parent": a["parent"],
            "environment": environment(),
            "seed": seed,
            "task": a["task"],
            "sources": a["sources"],
            "rows": rows,
            "script": digest(Path(__file__).read_bytes()),
            "audit": digest((prior / "audit.npz").read_bytes()),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", action="store_true")
    controls = parser.parse_args().controls
    root = Path("artifacts/eight_v3" if controls else "artifacts/regions_v3")
    with lock(root):
        for task in ("mnist", "fashion"):
            raw, y = read(task)
            for src in sorted(Path("artifacts/images_v1").glob(task + "_cnn_*_0")):
                out = root / src.name
                if (out / "done.json").exists():
                    continue
                out.mkdir(exist_ok=True)
                trial(src, out, raw, y, controls)
