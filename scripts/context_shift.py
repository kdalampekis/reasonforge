import copy
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F
from vision_probe import embed
from vision_train import ROOT, SEEDS, dataset, model

from reasonforge.memory import atomic, lock
from reasonforge.training import checkpoint


def features(images):
    a = np.arange(32) - 15.5
    dist = np.argsort((a[:, None] ** 2 + a**2).ravel(), kind="stable")
    out = {}
    for name, idx in [("outer", dist[-256:]), ("center", dist[:256])]:
        z = images.flatten(2)[:, :, idx].numpy()
        out[name] = np.concatenate(
            [z.mean(2), z.std(2), *((z < t).mean(2) for t in np.arange(0.1, 1, 0.1))], 1
        )
    return out


def fit_proxy(x, y, tr):
    return {
        k: make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.25, max_iter=500, class_weight="balanced"),
        )
        .fit(v[tr], y[tr])
        .predict(v)
        for k, v in features(x).items()
    }


def fit_heads(h, y, tr, rep, proxies, base, seed):
    rng = np.random.default_rng(seed)
    outputs = {}
    for key, p in proxies.items():
        ids = 2 * y[rep].numpy() + p[rep]
        masks = torch.tensor(
            np.stack([ids == j for j in np.unique(ids)]), dtype=torch.float32
        )
        masks /= masks.sum(1, keepdim=True)
        for method in ["mean", "max", "preserve"]:
            head = copy.deepcopy(base)
            opt = torch.optim.AdamW(head.parameters(), lr=0.0003)
            rng = np.random.default_rng(seed)
            curve = []
            for _ in range(160):
                b = rng.choice(tr, 32)
                z = head(h[b])
                loss = F.cross_entropy(z, y[b])
                risk = masks @ F.cross_entropy(head(h[rep]), y[rep], reduction="none")
                loss = loss + (risk.mean() if method == "mean" else risk.max())
                if method == "preserve":
                    teacher = base(h[b]).detach()
                    good = teacher.argmax(1) == y[b]
                    loss = loss + 0.25 * F.mse_loss(z[good], teacher[good])
                opt.zero_grad()
                loss.backward()
                opt.step()
                curve.append(loss.item())
            outputs[key + "_" + method] = (head, curve)
    return outputs


def measure(seed, x, y, tr, rep, dev, g, proxies, out):
    tick = time.monotonic()
    net = model("waterbirds")
    net.load_state_dict(
        torch.load(ROOT / f"waterbirds_{seed}/base.pt", weights_only=True)
    )
    net.eval()
    h = embed(net[:-1], x)
    old = embed(net[-1], h).argmax(1).numpy()
    p = {**proxies, "parent": old}
    shuffled = p["outer"].copy()
    shuffled[rep] = np.random.default_rng(seed).permutation(shuffled[rep])
    p["shuffle"] = shuffled
    heads = fit_heads(h, y, tr, rep, p, net[-1], seed)
    rows = []
    preds = {}
    label = y[dev].numpy()
    group = 2 * label + g[dev]
    for k, (head, curve) in heads.items():
        checkpoint(head, out / f"{k}.pt")
        pred = embed(head, h[dev]).argmax(1).numpy()
        preds[k] = pred
        ok = pred == label
        acc = [float(ok[group == j].mean()) for j in range(4)]
        rows.append(
            {
                "method": k,
                "accuracy": float(ok.mean()),
                "worst": min(acc),
                "lost": int(((old[dev] == label) & ~ok).sum()),
                "groups": acc,
                "curve": curve,
            }
        )
    assoc = {}
    for k in ("outer", "center"):
        v = p[k][dev]
        correct = old[dev] == label
        assoc[k] = {
            "place_by_group": [
                float((v == g[dev])[group == j].mean()) for j in range(4)
            ],
            "error_by_conflict": [
                float((~correct)[(v != label) == j].mean()) for j in (0, 1)
            ],
            "conflicts": int((v != label).sum()),
            "intact_failures": dev[(v != label) & ~correct].tolist(),
        }
    np.savez_compressed(out / "pred.npz", **preds, outer=p["outer"], center=p["center"])
    atomic(
        out / "done.json",
        {
            "seed": seed,
            "rows": rows,
            "assoc": assoc,
            "seconds": time.monotonic() - tick,
        },
    )
    print(seed, assoc["outer"]["error_by_conflict"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = Path("artifacts/context_v6")
    with lock(root):
        x, y, (tr, rep, dev), g = dataset("waterbirds")
        proxies = fit_proxy(x, y.numpy(), tr)
        for seed in SEEDS:
            out = root / str(seed)
            out.mkdir(exist_ok=True)
            if not (out / "done.json").exists():
                measure(seed, x, y, tr, rep, dev, g, proxies, out)
