import json
import time
from pathlib import Path

import numpy as np
import torch
from fetch_idx import read
from images import model, paint, scores
from torch.nn import functional as F

from reasonforge.core import digest
from reasonforge.lab.patches import integer_scores
from reasonforge.memory import atomic


def load(path, sha):
    assert digest(path.read_bytes()) == sha
    net = model("cnn")
    net.load_state_dict(torch.load(path, weights_only=True))
    return net


def main() -> None:
    torch.set_num_threads(2)
    for task in ("mnist", "fashion"):
        raw, y = read(task)
        for seed in (11, 23, 37, 53, 71):
            name = f"{task}_cnn_{seed}_0"
            out = Path("artifacts/regions_v3") / name
            if not (out / "done.json").exists() or (out / "recheck.json").exists():
                continue
            tick = time.perf_counter()
            a = json.loads((out / "done.json").read_text())
            ids = a["sources"]
            u = F.pad(torch.Tensor(raw[ids][:, None]) / 255, (2, 2, 2, 2))
            batch = torch.cat([paint(u, torch.full((len(ids),), k)) for k in range(8)])
            assert torch.equal(
                batch[:, :, 2:-2, 2:-2], u[:, :, 2:-2, 2:-2].repeat(8, 1, 1, 1)
            )

            def decisions(net, batch=batch, ids=ids):
                return np.concatenate(
                    [integer_scores(net, b) for b in batch.split(32)]
                ).reshape(8, len(ids), 10)

            src = Path("artifacts/images_v1") / name
            old = decisions(load(src / "base.pt", a["parent"]))
            audit = Path("artifacts/patch_v2") / name
            selection = json.loads((audit / "done.json").read_text())["selected"]
            assert np.array_equal(
                old,
                np.load(audit / "audit.npz")["numerators"][
                    :, [i for i, _ in selection]
                ],
            )
            rows = []
            for r in a["rows"]:
                m = r["method"]
                if m not in ("failure", "mean", "worst", "mean8", "failure8"):
                    continue
                n = r["n"]
                z = decisions(load(out / f"{m}.pt", r["sha"])).argmax(2).T[:n]
                detail = np.load(out / f"{m}.npz")
                mask = detail["region"]
                assert np.all(
                    old.argmax(2).T[:n][mask]
                    != np.broadcast_to(y[ids[:n], None], mask.shape)[mask]
                )
                correct = z == y[ids[:n], None]
                rows.append(
                    {
                        "method": m,
                        "region_correct": int((correct | ~mask).all(1).sum()),
                        "region_total": n,
                        "disagree": int((correct != detail["fixed"]).sum()),
                        "pred": z.tolist(),
                    }
                )
            clean = Path("artifacts/images_v1") / (name[:-1] + "1")
            meta = json.loads((clean / "done.json").read_text())
            net = load(clean / "base.pt", meta["rows"][0]["sha"])
            idx = meta["sources"]["repair"][:128]
            native = F.pad(torch.Tensor(raw[idx][:, None]) / 255, (2, 2, 2, 2))
            # No clipping, exact inverse, no foreground editing.
            shifts = [native.roll(i, 3) for i in (-2, -1, 0, 1, 2)]
            assert all(
                torch.equal(v.roll(-i, 3), native) for i, v in zip(range(-2, 3), shifts)
            )
            p = scores(net, torch.cat(shifts)).argmax(1).view(5, -1).numpy()
            changes = (p != p[2]).any(0)
            atomic(
                out / "recheck.json",
                {
                    "rows": rows,
                    "seconds": time.perf_counter() - tick,
                    "screen": {
                        "sources": idx,
                        "checkpoint": meta["rows"][0]["sha"],
                        "pred": p.tolist(),
                        "vary": int(changes.sum()),
                        "correct_to_wrong": int((changes & (p[2] == y[idx])).sum()),
                    },
                },
            )
            print(name, rows[0]["region_correct"], flush=True)


if __name__ == "__main__":
    main()
