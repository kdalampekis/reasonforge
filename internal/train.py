import copy
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector as vec
from torch.nn.utils import vector_to_parameters as put

from internal.domain import ROOT, SEEDS, parent, replay, write
from internal.mechanism import diagnose, enumerate_masks
from reasonforge.lab.geometry import rank_limit, remove_conflict

ARMS = [
    "head",
    "layer",
    "target",
    "randomMask",
    "ordinaryMask",
    "randomDirection",
    "full",
    "project",
    "rank",
    "expand",
    "scratch",
]


def expand(m, seed):
    torch.manual_seed(seed + 100)
    new = copy.deepcopy(m)
    new[2] = nn.Linear(32, 20).double()
    new[4] = nn.Linear(20, 1).double()
    with torch.no_grad():
        new[2].weight[:16].copy_(m[2].weight)
        new[2].bias[:16].copy_(m[2].bias)
        new[4].weight.zero_()
        new[4].weight[:, :16].copy_(m[4].weight)
        new[4].bias.copy_(m[4].bias)
    return new


def fit(d, seed):
    d.mkdir()
    m, X, x, y, z, T, owners, R, N, plans, rows = parent(seed, d)
    before = vec(m.parameters()).detach()
    Y = torch.tensor(y, dtype=torch.double)
    err = (z > 0) != y
    start = time.process_time()
    picks, ordinary, layer, changed = diagnose(m, X, x, y, z, T, owners, R, N, d)
    middle = time.process_time()
    caps, frontier = enumerate_masks(m, X, z, y, changed, d)
    end = time.process_time()
    rng = np.random.default_rng(seed + 300)
    random = rng.permutation(16)[:4]
    logs = {}
    all_err = np.flatnonzero(err)
    scale = []
    for name in [*plans, *ARMS]:
        tick = time.process_time()
        model = expand(m, seed) if name == "expand" else copy.deepcopy(m)
        theta = vec(model.parameters()).detach()
        if name == "scratch":
            model.load_state_dict(torch.load(d / "init.pt", weights_only=True))
        if name == "expand":
            assert np.array_equal(replay(model, X)[0] > 0, z > 0)
        mask = torch.ones_like(theta)
        if name in (
            "target",
            "randomMask",
            "ordinaryMask",
            "head",
            "layer",
            "randomDirection",
        ):
            zeros = copy.deepcopy(model)
            with torch.no_grad():
                for v in zeros.parameters():
                    v.zero_()
                if name in ("head", "layer"):
                    for v in zeros[4 if name == "head" else layer].parameters():
                        v.fill_(1)
                else:
                    take = (
                        random
                        if name in ("randomMask", "randomDirection")
                        else ordinary
                        if name == "ordinaryMask"
                        else picks
                    )
                    zeros[2].weight[take, :] = 1
                    zeros[2].bias[take] = 1
            mask = vec(zeros.parameters()).detach()
        c = plans.get(name, all_err)
        opt = torch.optim.Adam(model.parameters(), lr=0.003)
        losses = []
        events = 0
        path = []
        for step in range(30):
            opt.zero_grad()
            v = model(X).flatten()
            b = nn.functional.binary_cross_entropy_with_logits(v, Y, reduction="none")
            loss = (b[x].mean() + b[c].mean()) / 2
            old = vec(model.parameters()).detach()
            if name == "project":
                g = vec(
                    torch.autograd.grad(
                        b[~err].mean(), list(model.parameters()), retain_graph=True
                    )
                )
            loss.backward()
            opt.step()
            with torch.no_grad():
                change = (vec(model.parameters()) - old) * mask
                if name == "project":
                    events += int((change @ g) > 0)
                    change = remove_conflict(change, g)
                if name == "target":
                    scale.append(change.norm().item())
                if name == "randomDirection":
                    unit = torch.tensor(rng.standard_normal(len(mask))) * mask
                    change = unit * scale[step] / unit.norm()
                if name in (
                    "head",
                    "layer",
                    "target",
                    "randomMask",
                    "ordinaryMask",
                    "project",
                    "randomDirection",
                ):
                    put(old + change, model.parameters())
                if name == "rank":
                    for u, w in zip(model.parameters(), m.parameters(), strict=True):
                        u.copy_(w + rank_limit(u - w, 2) if u.ndim == 2 else w)
            losses.append(loss.item())
            if step % 5 == 4:
                path.append(replay(model, X)[0])
        torch.save(model.state_dict(), d / f"{name}.pt")
        np.save(d / f"{name}.npy", np.stack(path))
        delta = vec(model.parameters()).detach() - theta
        assert np.isfinite(losses).all() and not delta[mask == 0].any()
        logs[name] = {
            "loss": losses,
            "changed": int((delta != 0).sum()),
            "total": len(theta),
            "norm": delta.norm().item(),
            "active": events,
            "cpu": time.process_time() - tick,
            "examples": c.tolist(),
        }
    assert torch.equal(before, vec(m.parameters()).detach())
    (d / "log.json").write_text(
        json.dumps(
            {
                "caps": caps,
                "frontier": frontier,
                "layer": layer,
                "random": random.tolist(),
                "runs": logs,
                "diagnosis": middle - start,
                "ablation": end - middle,
            },
            allow_nan=False,
        )
    )
    return rows


if __name__ == "__main__":
    ROOT.mkdir()
    table = []
    start = time.process_time()
    for seed in SEEDS:
        table.extend(fit(ROOT / str(seed), seed))
        print(seed, time.process_time() - start, flush=True)
    write("design", table)
    (ROOT / "done").touch()
