import json
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from vision_probe import embed, refit, samples
from vision_train import ROOT, SEEDS, TASKS, dataset, model

from reasonforge.core import digest
from reasonforge.discovery.search import explain
from reasonforge.memory import atomic, lock
from reasonforge.probability import circuits as pc
from reasonforge.training import checkpoint

NAMES = (
    "salient",
    "complement",
    "translation",
    "blur",
    "color",
    "border",
    "lighting",
    "patch",
)


def segment(h, head):
    pred = head(h).argmax(1)
    score = (h * head.weight[pred]).reshape(len(h), 64, 16).sum(1)
    mask = torch.zeros_like(score, dtype=torch.bool)
    mask.scatter_(1, score.argsort(descending=True, stable=True)[:, :4], True)
    return mask.reshape(-1, 1, 4, 4).repeat_interleave(8, 2).repeat_interleave(8, 3)


def transform(x, mask, code):
    z = x.clone()
    if code & 1:
        z = z.masked_fill(mask, 0.5)
    if code & 2:
        z = z.masked_fill(~mask, 0.5)
    if code & 4:
        z = F.pad(z, (3, 0, 0, 0), "reflect")[:, :, :, :32]
    if code & 8:
        z = F.avg_pool2d(z, 3, 1, 1, count_include_pad=False)
    if code & 16:
        z = z.mean(1, keepdim=True).expand(-1, 3, -1, -1).clone()
    if code & 32:
        z[:, :, :2, :] = 0.5
        z[:, :, 30:, :] = 0.5
        z[:, :, :, :2] = 0.5
        z[:, :, :, 30:] = 0.5
    if code & 64:
        z = z * 0.65
    if code & 128:
        z[:, :, 12:20, 12:20] = 0.5
    return z


def certify(pred):
    masks = np.arange(256)
    p = pc.bayes_network([((), [Q(1, 10)])] * 8)
    w = np.array([9 ** (8 - i.bit_count()) for i in range(256)])
    result = []
    for row in pred:
        flips = row != row[0]
        keep, minima = explain(masks, flips, 8)
        assert all(m & keep for m in minima)
        pr = pc.probabilistic_reason(p, row, 0, Q(19, 20))
        fixed = sum(1 << j for j in pr["fixed"])
        event = masks & fixed == 0
        assert Q(int(w[event & ~flips].sum()), int(w[event].sum())) == Q(
            pr["probability"]
        )
        count = pc.weighted_model_count(pc.compile_sdd(flips), [(9, 1)] * 8)
        assert count == int(w[flips].sum())
        result.append(
            {
                "keep": keep,
                "minima": minima,
                "prob": pr,
                "flip_mass": float(count / 10**8),
            }
        )
    return result


def conditional(flags, wrong):
    ids = flags @ (1 << np.arange(8))
    train = ids[:256] + 256 * wrong[:256]
    counts = np.bincount(train, minlength=512)
    p = pc.learn_psdd(pc.compile_sdd(np.ones(512, int)), counts, 1)
    ac = pc.compile_arithmetic_circuit(p)
    rates = {}
    for j in np.unique(ids):
        e = {i: int(j >> i & 1) for i in range(8)}
        v = ac.evaluate({**e, 8: 1})[0] / ac.evaluate(e)[0]
        assert v == Q(int(counts[j + 256] + 1), int(counts[j] + counts[j + 256] + 2))
        rates[j] = float(v)
    return np.array([rates[i] for i in ids])


def discover(net, x, h, y):
    head = net[-1]
    mask = segment(h, head)
    z = embed(head, h)
    p = z.argmax(1).numpy()
    wrong = p != y
    sensitivity = []
    drift = []
    flags = []
    for j in range(8):
        a = embed(net[:-1], transform(x, mask, 1 << j))
        logits = embed(head, a)
        sensitivity.append((logits.softmax(1) - z.softmax(1)).abs().sum(1).numpy() / 2)
        drift.append((1 - F.cosine_similarity(a, h)).numpy())
        flags.append(logits.argmax(1).numpy() != p)
    scores = np.stack(sensitivity, 1)
    change = np.stack(flags, 1)
    rotation = np.stack(drift, 1)
    selection = (scores[:256] * (wrong[:256, None] - wrong[:256].mean())).mean(0)
    best = int(selection.argmax())
    rate = conditional(change, wrong)
    cube = []
    for start in range(0, 256, 8):
        batch = torch.cat(
            [transform(x[:32], mask[:32], j) for j in range(start, start + 8)]
        )
        cube.append(embed(net, batch).argmax(1).reshape(8, 32))
    pred = torch.cat(cube).T.numpy()
    assert np.array_equal(pred[:, 0], p[:32])
    assert np.array_equal(pred[:, 1 << np.arange(8)] != p[:32, None], change[:32])
    return {
        "mask": mask[:, 0].numpy(),
        "scores": scores,
        "drift": rotation,
        "flags": change,
        "rate": rate,
        "wrong": wrong,
        "selection": selection,
        "cube": pred,
    }, best


def fit(task, seed, x, y, tr, rep, dev, g, out):
    tick = time.monotonic()
    root = ROOT / f"{task}_{seed}"
    net = model(task)
    assert (
        digest((root / "base.pt").read_bytes())
        == json.loads((root / "base.json").read_text())["sha"]
    )
    net.load_state_dict(torch.load(root / "base.pt", weights_only=True))
    net.eval()
    h = embed(net[:-1], x)
    ids = np.random.default_rng(seed + 310).permutation(rep)[:512]
    a, j = discover(net, x[ids], h[ids], y[ids].numpy())
    cert = certify(a["cube"])
    target = ids[256:]
    label = y[target].numpy()
    risk = a["rate"][256:]
    chosen = a["scores"][256:, j]
    drift = a["drift"][256:].max(1)
    weights = {
        "natural": None,
        "balanced": samples(label),
        "selected": samples(label, 0.01 + chosen),
        "representation": samples(label, 0.01 + drift),
        "posterior": samples(label, risk),
    }
    heads = {"parent": net[-1]}
    curves = {}
    for key, w in weights.items():
        heads[key], curves[key] = refit(net[-1], h, y, tr, target, w, seed)
    import copy

    heads["guard"] = copy.deepcopy(net[-1])
    with torch.no_grad():
        for v, b in zip(heads["guard"].parameters(), heads["posterior"].parameters()):
            v.lerp_(b, 0.25)
    # Group labels enter only here.
    group = y[dev].numpy() if task != "waterbirds" else y[dev].numpy() * 2 + g[dev]
    predictions = {}
    rows = []
    for key, m in heads.items():
        checkpoint(m, out / f"{key}.pt")
        pred = embed(m, h[dev]).argmax(1).numpy()
        predictions[key] = pred
        ok = pred == y[dev].numpy()
        if key == "parent":
            old = ok
        acc = [float(ok[group == i].mean()) for i in np.unique(group)]
        rows.append(
            {
                "method": key,
                "accuracy": float(ok.mean()),
                "groups": acc,
                "worst": min(acc),
                "lost": int((old & ~ok).sum()),
            }
        )
    np.savez_compressed(out / "evidence.npz", **a, ids=ids, dev=dev, **predictions)
    atomic(
        out / "done.json",
        {
            "task": task,
            "seed": seed,
            "rows": rows,
            "selected": NAMES[j],
            "cert": cert,
            "curves": curves,
            "seconds": time.monotonic() - tick,
        },
    )
    print(task, seed, NAMES[j], time.monotonic() - tick, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/panel_v7")
    with lock(root):
        for task in TASKS:
            x, y, (tr, rep, dev), g = dataset(task)
            for seed in SEEDS:
                out = root / f"{task}_{seed}"
                out.mkdir(exist_ok=True)
                if not (out / "done.json").exists():
                    fit(task, seed, x, y, tr, rep, dev, g, out)
