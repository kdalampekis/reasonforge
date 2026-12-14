"""Exact finite ablation family and local gradient maps."""

import copy

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector as vec

from internal.domain import CAPS, replay


def gradients(m, X, y, z):
    # Per-example gradient of logit BCE, split into incoming neuron blocks.
    W = [m[i].weight.detach().numpy() for i in [0, 2, 4]]
    h = [X.numpy(), m[:2](X).detach().numpy(), m[:4](X).detach().numpy()]
    d = (1 / (1 + np.exp(-z)) - y)[:, None]
    pieces = []
    for layer in [2, 1, 0]:
        w = d[:, :, None] * h[layer][:, None, :]
        pieces.append(np.concatenate([w, d[:, :, None]], axis=2))
        if layer:
            d = (d @ W[layer]) * (h[layer] > 0)
    pieces.reverse()
    for ids in (np.arange(len(y)), np.flatnonzero((z > 0) != y)):
        if len(ids):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                m(X[ids]).ravel(), torch.tensor(y[ids], dtype=torch.double)
            )
            actual = vec(torch.autograd.grad(loss, list(m.parameters()))).numpy()
            assert np.allclose(actual, flatten(pieces, ids), atol=1e-11, rtol=1e-10)
    return pieces, h[-1]


def flatten(pieces, ids):
    return np.concatenate(
        [
            v
            for part in pieces
            for g in [part[ids].mean(0)]
            for v in (g[:, :-1].ravel(), g[:, -1])
        ]
    )


def stats(g, h):
    n = np.linalg.norm(g)
    k = np.linalg.norm(h)
    return [n, k, g.ravel() @ h.ravel() / (n * k) if n * k else np.nan]


def diagnose(m, X, x, y, z, T, owners, R, N, d):
    pieces, H = gradients(m, X, y, z)
    err = (z > 0) != y
    union = R.any(0)
    bad = union & err
    good = union & ~err
    assert bad.any() and good.any()

    def ratios(b, g):
        return [
            np.linalg.norm(v[b].mean(0), axis=1)
            / (1e-9 + np.linalg.norm(v[g].mean(0), axis=1))
            for v in pieces
        ]

    a = ratios(bad, good)[1]
    b = ratios(err, ~err)[1]
    layer_scores = []
    for v in pieces[:2]:
        mag = np.linalg.norm(v[bad].mean(0))
        layer_scores.append(mag / (1e-9 + np.linalg.norm(v[good].mean(0))))
    picks = np.argsort(-a, kind="stable")[:4]
    ordinary = np.argsort(-b, kind="stable")[:4]
    global_g = flatten(pieces, good)
    masks = np.vstack([T, R, N])
    # T and R can be mixed. N lists exact minimal reversals, not their supersets.
    rows = []
    B = masks & err
    G = masks & ~err
    delta = []
    for j, (u, v) in enumerate(zip(B, G, strict=True)):
        ref = v if v.any() else good
        gradients_bad = flatten(pieces, u) if u.any() else np.zeros_like(global_g)
        gradients_good = flatten(pieces, ref)
        delta.append(
            [int(u.sum()), int(v.sum()), *stats(gradients_bad, gradients_good)]
        )
        rows.append([gradients_bad, gradients_good])

    def means(mask):
        return (mask.astype(float) @ H) / np.maximum(1, mask.sum(1, keepdims=True))

    layer = []
    neuron: list = []
    for block in pieces:
        gb = block[bad].mean(0)
        gg = block[good].mean(0)
        layer.append(stats(gb, gg))
        neuron.extend(stats(u, v) for u, v in zip(gb, gg, strict=True))
    abl = []
    for j in range(16):
        copy_m = copy.deepcopy(m)
        with torch.no_grad():
            copy_m[-1].weight[:, j] = 0
        abl.append(replay(copy_m, X)[0] > 0)
    changed = np.stack(abl) != (z > 0)
    fix = changed.astype(int) @ B.astype(int).T
    damage = changed.astype(int) @ G.astype(int).T
    np.savez_compressed(
        d / "diagnosis.npz",
        activation=H,
        correct=means(G),
        wrong=means(B),
        groups=np.array(delta),
        gradients=np.array(rows),
        layers=layer,
        neurons=neuron,
        picks=picks,
        ordinary=ordinary,
        layerScores=layer_scores,
        flips=changed,
        fix=fix,
        damage=damage,
        protected=good,
        repair=bad,
    )
    return picks, ordinary, int(np.argmax(layer_scores)) * 2, changed


def envelope(C, D):
    best = -1
    frontier = []
    for damage in np.unique(D):
        ids = np.flatnonzero(D == damage)
        val = C[ids].max()
        if val > best:
            frontier.append((int(val), int(damage)))
            best = val
    return frontier


def enumerate_masks(m, X, z, y, changed, d):
    # Explicit evaluation order. Add active contributions from index 0 up.
    H = m[:4](X).detach().numpy()
    a = H * m[-1].weight.detach().numpy()
    bias = m[-1].bias.item()
    err = (z > 0) != y
    counts = []
    closest = np.inf
    for start in range(0, 65536, 2048):
        masks = np.arange(start, start + 2048)
        logits = np.full((len(masks), len(y)), bias)
        for j in range(16):
            np.add(logits, a[:, j], out=logits, where=((masks >> j) & 1 == 0)[:, None])
        closest = min(closest, float(abs(logits).min()))
        flips = (logits > 0) != (z > 0)
        counts.append(np.stack([flips[:, err].sum(1), flips[:, ~err].sum(1)], axis=1))
        if not start:
            assert not flips[0].any()
        for j in range(16):
            if start <= 2**j < start + 2048:
                assert np.array_equal(flips[2**j - start], changed[j])
    C, D = np.concatenate(counts).T
    np.savez(d / "frontier.npz", corrected=C, damaged=D, smallestAbs=closest)
    frontier = envelope(C, D)
    chosen = {}
    for cap in CAPS:
        ok = np.flatnonzero(D <= int(cap * (~err).sum()))
        j = ok[np.lexsort((ok, np.bitwise_count(ok), D[ok], -C[ok]))[0]]
        mask = copy.deepcopy(m)
        with torch.no_grad():
            mask[-1].weight[:, [i for i in range(16) if j >> i & 1]] = 0
        flips = (replay(mask, X)[0] > 0) != (z > 0)
        assert flips[err].sum() == C[j] and flips[~err].sum() == D[j]
        chosen[str(cap)] = int(j)
        torch.save(mask.state_dict(), d / f"cap{cap}.pt")
    return chosen, frontier
