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
from reasonforge.lab.patches import integer_scores, select
from reasonforge.memory import atomic, lock
from reasonforge.training import checkpoint


def trial(
    src: Path, out: Path, raw: np.ndarray, y: np.ndarray, controls: bool = False
) -> dict:
    data = json.loads((src / "done.json").read_text())
    seed = data["seed"]
    parent = model(data["architecture"])
    sha = digest((src / "base.pt").read_bytes())
    assert sha == data["rows"][0]["sha"]
    parent.load_state_dict(torch.load(src / "base.pt", weights_only=True))

    def batch(part):
        ids = data["sources"][part]
        return F.pad(torch.Tensor(raw[ids][:, None]) / 255, (2, 2, 2, 2)), torch.tensor(
            y[ids], dtype=torch.long
        )

    x, t = batch("train")
    x = paint(x, torch.tensor(data["train_codes"]))
    u, v = batch("repair")
    z, b = batch("dev")
    tick = time.perf_counter()
    codes = torch.cat([paint(u[:128], torch.full((128,), i)) for i in range(8)])
    q = np.concatenate([integer_scores(parent, c) for c in codes.split(32)]).reshape(
        8, 128, 10
    )
    fp = scores(parent, codes).argmax(1).view(8, 128).numpy()
    p = q.argmax(2)
    rng = np.random.default_rng(seed)
    chosen = []
    for i, label in enumerate(v[:128].tolist()):
        a = 7 * (label % 2)
        if (
            p[a, i] == fp[a, i] == label
            and p[7 - a, i] != label
            and fp[7 - a, i] != label
        ):
            chosen.append((i, select(q[:, i], label, a, rng)))
        if len(chosen) == 32:
            break
    audit = time.perf_counter() - tick
    np.savez_compressed(out / "audit.npz", numerators=q, fp=fp)
    result = {
        "parent": sha,
        "seed": seed,
        "task": data["dataset"],
        "kind": data["architecture"],
        "selected": chosen,
        "sources": [data["sources"]["repair"][i] for i, _ in chosen],
        "audit": audit,
        "disagreements": int((fp != p).sum()),
        "rows": [],
    }
    if not chosen:
        return result
    ids = [i for i, _ in chosen]
    aligned = paint(u[ids], 7 * (v[ids] % 2))
    old = np.load(src / "base.npy")
    methods = ["continued", *chosen[0][1]]
    if controls:
        history = json.loads(
            (Path("artifacts/patch_v2") / src.name / "done.json").read_text()
        )
        assert json.loads(json.dumps(chosen)) == history["selected"]
        methods = ["random_size", "occlusion_size", "failure_pair"]
        for i, r in chosen:
            label = int(v[i])
            a = 7 * (label % 2)
            k = (a ^ r["verified"]).bit_count()
            order = sorted([1, 2, 4], key=lambda j: q[a ^ j, i, label])
            r.update(
                random_size=a ^ int(rng.choice([1, 2, 4], size=k, replace=False).sum()),
                occlusion_size=a ^ sum(order[:k]),
                failure_pair=r["failure"],
            )
    for method in methods:
        net = copy.deepcopy(parent)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0003, weight_decay=0.0001)
        gen = torch.Generator().manual_seed(seed + 91)
        edit = (
            [r[method] for _, r in chosen] if method != "continued" else [0] * len(ids)
        )
        extra = paint(u[ids], torch.tensor(edit))
        assert torch.equal(extra[:, :, 2:-2, 2:-2], u[ids, :, 2:-2, 2:-2])
        curve = []
        tick = time.perf_counter()
        for _ in range(2):
            for idx in torch.randperm(len(x), generator=gen).split(128):
                draw = torch.randint(len(ids), (32,), generator=gen)
                inputs, target = x[idx], t[idx]
                if method != "continued":
                    inputs[:32], target[:32] = extra[draw], v[ids][draw]
                logits = net(inputs)
                loss = F.cross_entropy(logits, target)
                if method in ("hybrid", "failure_pair"):
                    loss = loss + F.mse_loss(logits[:32], net(aligned[draw]))
                opt.zero_grad()
                loss.backward()
                nnorm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), float("inf"), error_if_nonfinite=True
                )
                opt.step()
                curve.append([loss.item(), nnorm.item()])
        elapsed = time.perf_counter() - tick
        path = out / f"{method}.pt"
        checkpoint(net, path)
        pred = np.stack(
            [
                scores(net, paint(z, torch.full_like(b, i))).argmax(1).numpy()
                for i in range(8)
            ]
        )
        np.save(out / f"{method}.npy", pred)
        row = {
            "method": method,
            "seconds": elapsed,
            "curve": curve,
            "sha": digest(path.read_bytes()),
            "drift": float((pred != old).mean()),
            "robust": int((pred == b.numpy()).all(0).sum()),
            "same_failure": sum(i == r["failure"] for i, (_, r) in zip(edit, chosen))
            if method != "continued"
            else None,
        }
        for k, c in [
            ("iid", data["iid"]),
            ("independent", data["independent"]),
            ("reverse", 7 * (1 - b.numpy() % 2)),
        ]:
            row[k] = float((pred[c, np.arange(len(b))] == b.numpy()).mean())
        result["rows"].append(row)
    return result


def main() -> None:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", action="store_true")
    controls = parser.parse_args().controls
    root = Path("artifacts/patch_controls" if controls else "artifacts/patch_v2")
    with lock(root):
        for task in ("mnist", "fashion"):
            raw, y = read(task)
            for src in sorted(Path("artifacts/images_v1").glob(task + "_*_0")):
                out = root / src.name
                if (out / "done.json").exists():
                    continue
                out.mkdir()
                result = trial(src, out, raw, y, controls)
                result.update(
                    environment=environment(),
                    script=digest(Path(__file__).read_bytes()),
                )
                atomic(out / "done.json", result)
                print(
                    src.name,
                    len(result["selected"]),
                    [r["reverse"] for r in result["rows"]],
                    flush=True,
                )


if __name__ == "__main__":
    main()
