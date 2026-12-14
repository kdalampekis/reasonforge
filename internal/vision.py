"""Archived CNNs. Run in a separate float32 interpreter with PYTHONPATH=src:.:scripts."""

import copy
import csv
import hashlib
import json
import time
from pathlib import Path

import images
import numpy as np
import torch
import vision_train

from learning.formal import reasons

ROOT = Path("artifacts/lr05_vision")
TASKS = ["mnist", "pets", "waterbirds"]
SEEDS = [11, 23, 37]


def load(task, seed, phase):
    if task == "mnist":
        src = Path(f"artifacts/images_v1/mnist_cnn_{seed}_0")
        meta = json.loads((src / "done.json").read_text())
        ids = np.array(meta["sources"][phase])[: 64 if phase == "repair" else 96]
        assert not set(meta["sources"]["repair"]) & set(meta["sources"]["dev"])
        raw, label = images.read("mnist")
        X = torch.nn.functional.pad(
            torch.tensor(raw[ids, None], dtype=torch.float32) / 255, (2, 2, 2, 2)
        )
        y = torch.tensor(label[ids], dtype=torch.long)
        m = images.model("cnn")
        group = None
    else:
        src = vision_train.ROOT / f"{task}_{seed}"
        X, y, (_, rep, dev), g = vision_train.dataset(task)
        assert not set(rep) & set(dev)
        ids = rep[:64] if phase == "repair" else dev[:96]
        group = g[ids] if phase == "dev" and task == "waterbirds" else None
        X, y = X[ids], y[ids]
        m = vision_train.model(task)
    file = src / "base.pt"
    m.load_state_dict(torch.load(file, weights_only=True))
    return m.eval(), X, y, ids, group, hashlib.sha256(file.read_bytes()).hexdigest()


def variants(task, X):
    code = torch.arange(8).repeat(len(X))
    v = X.repeat_interleave(8, dim=0)
    if task == "mnist":
        return images.paint(v, code)
    for j, (r, c) in enumerate([(0, 0), (0, 28), (28, 0)]):
        v[(code >> j) & 1 == 1, :, r : r + 4, c : c + 4] = 0.5
    assert torch.equal(v[::8], X)
    return v


@torch.no_grad()
def features(m, X):
    return torch.cat([m[:-1](b) for b in X.split(64)])


def explain(pred, y):
    table = pred.reshape(-1, 8)
    mask = np.zeros_like(table, dtype=bool)
    terms = []
    for i, row in enumerate(table):
        s, n = reasons(row == row[0], 0)
        terms.append([s, n])
        if row[0] == y[i]:
            mask[i, n] = True
    return mask.ravel(), terms


def fit(task, seed, d):
    d.mkdir()
    torch.manual_seed(seed)
    m, X, y, ids, _, sha = load(task, seed, "repair")
    h = features(m, variants(task, X))
    Y = y.repeat_interleave(8)
    base = m[-1]
    pred = base(h).detach().argmax(1).numpy()
    witness, terms = explain(pred, y.numpy())
    wrong = pred != Y.numpy()
    assert np.all(wrong[witness])
    block = h.shape[1] // 64
    flips = []
    for j in range(64):
        v = h.clone()
        v[:, j * block : (j + 1) * block] = 0
        flips.append(base(v).detach().argmax(1).numpy())
    ablated = np.stack(flips)
    ok = ablated == Y.numpy()

    def pick(mask):
        score = (ok[:, mask].sum(1) / max(1, mask.sum())) - (~ok[:, ~wrong]).mean(1)
        return np.argsort(-score, kind="stable")[:8]

    choices = {
        "target": pick(witness),
        "ordinary": pick(wrong),
        "random": np.random.default_rng(seed).permutation(64)[:8],
        "full": np.arange(64),
    }
    history: dict = {}
    for name, index in choices.items():
        head = copy.deepcopy(base)
        mask = torch.zeros_like(head.weight)
        mask.reshape(len(mask), 64, block)[:, index, :] = 1
        opt = torch.optim.Adam(head.parameters(), lr=0.001)
        history[name] = []
        for _ in range(30):
            opt.zero_grad()
            v = head(h)
            loss = torch.nn.functional.cross_entropy(v, Y)
            loss.backward()
            head.weight.grad.mul_(mask)
            head.bias.grad = None
            opt.step()
            history[name].append(loss.item())
        assert torch.equal(head.weight[mask == 0], base.weight[mask == 0])
        torch.save(head.state_dict(), d / f"{name}.pt")
    np.savez(
        d / "repair.npz",
        ids=ids,
        labels=Y.numpy(),
        witness=witness,
        pred=pred,
        ablation=ablated,
        **choices,
    )
    (d / "training.json").write_text(
        json.dumps({"sha": sha, "terms": terms, "loss": history}, allow_nan=False)
    )


def audit(task, seed, d):
    m, X, y, ids, group, sha = load(task, seed, "dev")
    with np.load(d / "repair.npz") as a:
        assert not np.intersect1d(a["ids"], ids).size
        count = a["witness"].sum()
    assert sha == json.loads((d / "training.json").read_text())["sha"]
    clean = features(m, X)
    h = features(m, variants(task, X))
    rows = []
    outputs = {"ids": ids, "y": y.numpy()}
    families = {}
    for name in ["parent", "target", "ordinary", "random", "full"]:
        if name != "parent":
            m[-1].load_state_dict(torch.load(d / f"{name}.pt", weights_only=True))
        pred = m[-1](h).detach().argmax(1).numpy()
        nat = m[-1](clean).detach().argmax(1).numpy()
        correct = nat == y.numpy()
        hits = pred.reshape(-1, 8) == y.numpy()[:, None]
        w, t = explain(pred, y.numpy())
        outputs[name] = pred
        outputs[name + "Natural"] = nat
        families[name] = t
        worst = None
        if group is not None:
            outputs["background"] = group
            sizes = [
                (group == i) & (y.numpy() == j) for i in range(2) for j in range(2)
            ]
            if all(z.any() for z in sizes):
                worst = min(100 * correct[z].mean() for z in sizes)
        rows.append(
            {
                "task": task,
                "seed": seed,
                "arm": name,
                "repairWitnesses": count,
                "devWitnesses": w.sum(),
                "natural": 100 * correct.mean(),
                "domain": 100 * hits.mean(),
                "robust": 100 * hits.all(1).mean(),
                "worst": worst,
            }
        )
    np.savez(d / "dev.npz", **outputs)
    (d / "families.json").write_text(json.dumps(families))
    return rows


if __name__ == "__main__":
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ROOT.mkdir()
    start = time.process_time()
    for t in TASKS:
        for s in SEEDS:
            fit(t, s, ROOT / f"{t}_{s}")
        print(t, time.process_time() - start, flush=True)
    results = [
        row for t in TASKS for s in SEEDS for row in audit(t, s, ROOT / f"{t}_{s}")
    ]
    with open("internal/images.csv", "x") as file:
        writer = csv.DictWriter(file, list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
