import sys

import numpy as np
import torch
from torch import nn

from reuse.core import ROOT, I, Net, T, X, codes, data, forward, reason, save
from reuse.run import FIXED


def info(p, y):
    sets = []
    valid = []
    overlap = []
    survive = []
    for i in I:
        terms = reason(p, i, I)[0]
        sets.append(set(terms))
        valid.extend([bool(np.all(y[((I ^ i) & a) == 0] == p[i])) for a in terms])
        overlap.extend(
            [
                (a & b).bit_count() / (a | b).bit_count()
                for a in terms
                for b in terms
                if a < b
            ]
        )
        survive.extend([any(not (a & (1 << j)) for a in terms) for j in range(6)])
    return sets, {
        "count": np.mean(list(map(len, sets))),
        "valid": np.mean(valid),
        "survive": np.mean(survive),
        "overlap": np.mean(overlap) if overlap else "",
    }


def recode(z, p, y):
    out = {}
    for name, code in [
        ("raw", I),
        ("reverse", X[:, ::-1] @ (1 << np.arange(6))),
        ("gray", I ^ (I >> 1)),
    ]:
        h = code[z]
        q = p[np.argsort(code)]
        assert np.array_equal(q[h], p[z])
        d = np.unique(h)
        out[name] = np.mean([len(reason(q, x, d)[0]) for x in d])
        loss = np.minimum(*[np.bincount(h[y == j], minlength=64) for j in [0, 1]]).sum()
        if name == "raw":
            baseline = loss
        else:
            assert loss == baseline
    assert out["raw"] == out["reverse"]
    return out


def head(seed):
    torch.manual_seed(seed)
    return nn.Linear(6, 1, dtype=torch.double)


def step(opt, z, y):
    opt.zero_grad()
    loss = nn.functional.binary_cross_entropy_with_logits(
        z.flatten(), torch.tensor(y, dtype=torch.double)
    )
    loss.backward()
    opt.step()


def main(study):
    org = []
    probes = []
    seq = []
    a, _, c, d, e, _ = X.T
    tasks = [(a & X[:, 1]) | (d & e), c ^ e]
    for law in range(1, 5):
        for k in range(8):
            seed, y, tr, v = data(study, law, k)
            test = np.r_[v, v ^ 32]
            for mode in FIXED:
                key = {"seed": seed, "law": law, "mode": mode}
                path = ROOT / str(study) / str(seed) / mode
                m = Net()
                with torch.no_grad():
                    m.load_state_dict(torch.load(path / "20.pt", weights_only=True))
                    before, _ = info((m(T).numpy() > 0).astype(int), y)
                    m.load_state_dict(torch.load(path / "60.pt", weights_only=True))
                    h, _, z = forward(m, T)
                    enc = h[-1]
                    p = (z.numpy() > 0).astype(int)
                    after, desc = info(p, y)
                    stable = np.mean(
                        [
                            len(i & j) / len(i | j)
                            for i, j in zip(before, after, strict=True)
                        ]
                    )
                    q = (m(T, 2).numpy() > 0).astype(int)
                    org.append(
                        dict(**key, stable=stable, **desc, **recode(codes(h)[1], q, y))
                    )
                heads = []
                for task, labels in enumerate(tasks):
                    for n in [4, 12, 24]:
                        u = np.r_[tr[:n], tr[:n] ^ 32]
                        probe = head(seed + task)
                        opt = torch.optim.Adam(probe.parameters(), lr=0.05)
                        for t in range(41):
                            if t in [0, 5, 20, 40]:
                                wrong = (
                                    probe(enc[test]).detach().numpy().flatten() > 0
                                ) != labels[test]
                                probes.append(
                                    dict(**key, task=task, n=n, t=t, error=wrong.mean())
                                )
                            if t < 40:
                                step(opt, probe(enc[u]), labels[u])
                    new = head(seed + task)
                    heads.append(new)
                    opt = torch.optim.Adam(
                        [*m.layers[:2].parameters(), *new.parameters()], lr=0.05
                    )
                    for _ in range(20):
                        step(opt, new(forward(m, T[u])[0][-1]), labels[u])
                    with torch.no_grad():
                        hnew, _, logits = forward(m, T[test])
                        scores = [
                            (
                                (f(hnew[-1]).numpy().flatten() > 0) != tasks[i][test]
                            ).mean()
                            for i, f in enumerate(heads)
                        ]
                        seq.append(
                            dict(
                                **key,
                                task=task,
                                original=(p[test] != y[test]).mean(),
                                old=((logits.numpy() > 0) != y[test]).mean(),
                                one=scores[0],
                                current=scores[-1],
                            )
                        )
        print(law, flush=True)
    save(f"organization{study}", org)
    save(f"probe{study}", probes)
    save(f"sequential{study}", seq)


if __name__ == "__main__":
    main(int(sys.argv[1]))
