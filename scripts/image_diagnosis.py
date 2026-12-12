import json
import time
from pathlib import Path

import numpy as np
import torch
from fetch_idx import read
from images import learn, model, paint, scores
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector as vec

from reasonforge.core import digest
from reasonforge.lab.patches import integer_scores
from reasonforge.memory import atomic, lock
from reasonforge.regions.cube import regions
from reasonforge.training import checkpoint


def parent(name):
    root = Path("artifacts/images_v1") / name
    d = json.loads((root / "done.json").read_text())
    assert digest((root / "base.pt").read_bytes()) == d["rows"][0]["sha"]
    m = model("cnn")
    m.load_state_dict(torch.load(root / "base.pt", weights_only=True))
    return m, d


def diagnose(name, x, y, seed):
    net, _ = parent(name)
    root = Path("artifacts/patch_v2") / name
    a = json.loads((root / "done.json").read_text())
    chosen = a["selected"]
    q = np.load(root / "audit.npz")["numerators"]
    weights = regions(q, chosen, y.numpy(), seed)
    ids = [i for i, _ in chosen]
    labels = y[ids]
    cube = torch.stack([paint(x[ids], torch.full_like(labels, i)) for i in range(8)], 1)
    z = net(cube.flatten(0, 1)).reshape(len(ids), 8, 10)
    ref = z[torch.arange(len(ids)), 7 * (labels % 2)]
    loss = F.cross_entropy(
        z.transpose(1, 2), labels[:, None].expand(-1, 8), reduction="none"
    ) / 4 + (z - ref[:, None]).square().mean(2)
    grads = {}
    for key in ("failure", "mean", "random", "oracle", "verified", "worst"):
        w = weights.get(key, weights["mean"]).float()
        if key == "worst":
            ce = F.cross_entropy(
                z.transpose(1, 2), labels[:, None].expand(-1, 8), reduction="none"
            )
            w = F.one_hot(ce.masked_fill(w == 0, -torch.inf).argmax(1), 8).float()
        val = (loss * w / w.sum(1, keepdim=True)).sum(1).mean()
        g = vec(torch.autograd.grad(val, tuple(net.parameters()), retain_graph=True))
        grads[key] = g.double()
    g0 = grads["failure"]
    wrong = q.argmax(2) != y[:128].numpy()
    return {
        "gradients": {
            k: [
                float(F.cosine_similarity(g0, g, dim=0)),
                float((g - g0).norm() / g0.norm()),
            ]
            for k, g in grads.items()
        },
        "wrong": int(wrong.sum()),
        "selected_wrong": int(wrong[:, ids].sum()),
        "region": int(weights["mean"].sum()),
        "singleton": int((weights["mean"].sum(1) == 1).sum()),
        "sources": len(ids),
    }


def run(task, seed, out, raw, labels):
    tick = time.perf_counter()
    name = f"{task}_cnn_{seed}_0"
    _, d = parent(name)

    def batch(part):
        ids = d["sources"][part]
        return F.pad(torch.Tensor(raw[ids][:, None]) / 255, (2, 2, 2, 2)), torch.tensor(
            labels[ids], dtype=torch.long
        )

    u, v = batch("repair")
    info = diagnose(name, u, v, seed)
    x, y = batch("train")
    test, truth = batch("dev")
    other = "mnist" if task == "fashion" else "fashion"
    pre, pd = parent(f"{other}_cnn_{seed}_1")
    rows = []
    for arm in ("scratch", "head", "fine", "shallow"):
        torch.manual_seed(seed)
        net = model("cnn")
        if arm in ("head", "fine"):
            net[:-1].load_state_dict(pre[:-1].state_dict())
        if arm == "head":
            net[:-1].requires_grad_(False)
        if arm == "shallow":
            net = nn.Sequential(
                nn.Conv2d(1, 12, 3, padding=1),
                nn.ReLU(),
                nn.AvgPool2d(2),
                nn.Flatten(),
                nn.Linear(3072, 10),
            )
        start = time.perf_counter()
        curve = learn(net, x, y, seed, 2, "base")
        elapsed = time.perf_counter() - start
        path = out / f"{arm}.pt"
        checkpoint(net, path)
        pred = scores(net, test).argmax(1)
        ids = torch.where(scores(net, u).argmax(1) == v)[0][:8]
        assert len(ids) == 8
        grid = torch.cat(
            [u[ids].roll((i, j), (2, 3)) for i in range(-2, 3) for j in range(-2, 3)]
        )
        fp = scores(net, grid).argmax(1).reshape(5, 5, 8).numpy()
        q = (
            np.concatenate([integer_scores(net, b) for b in grid.split(32)])
            .argmax(1)
            .reshape(5, 5, 8)
        )
        diff = q != q[2, 2]
        joint = diff & ~diff[2:3] & ~diff[:, 2:3]
        rows.append(
            {
                "method": arm,
                "sha": digest(path.read_bytes()),
                "seconds": elapsed,
                "curve": curve,
                "accuracy": float((pred == truth).float().mean()),
                "ids": ids.tolist(),
                "pred": q.tolist(),
                "disagree": int((fp != q).sum()),
                "vary": int(diff.any((0, 1)).sum()),
                "joint": int(joint.any((0, 1)).sum()),
                "center_wrong": int((q[2, 2] != v[ids].numpy()).sum()),
            }
        )
    atomic(
        out / "done.json",
        {
            "task": task,
            "seed": seed,
            "seconds": time.perf_counter() - tick,
            "pretrained": pd["rows"][0]["sha"],
            "diagnosis": info,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/native_v4")
    with lock(root):
        for task in ("mnist", "fashion"):
            raw, labels = read(task)
            for seed in (11, 23, 37, 53, 71):
                out = root / f"{task}_{seed}"
                if (out / "done.json").exists():
                    continue
                out.mkdir(exist_ok=True)
                run(task, seed, out, raw, labels)
                print(out, flush=True)
