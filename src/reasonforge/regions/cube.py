import numpy as np
import torch


def regions(
    q: np.ndarray, chosen: list, labels: np.ndarray, seed: int
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    codes = np.arange(8)
    rows = []
    for i, r in chosen:
        y = int(labels[i])
        a = 7 * (y % 2)
        f = a ^ 7
        p = q[:, i].argmax(1)
        mask = a ^ r["verified"]

        def region(m, f=f):
            return ((codes ^ f) & m) == 0

        ok = region(mask)
        if (
            p[a] != y
            or p[f] == y
            or r["failure"] != f
            or not np.all(p[ok] == p[f])
            or any(
                np.all(p[region(m)] == p[f])
                for m in range(8)
                if m.bit_count() < mask.bit_count()
            )
        ):
            raise ValueError("invalid certificate")
        k = mask.bit_count()
        approx = sum(sorted([1, 2, 4], key=lambda j: q[a ^ j, i, y])[:k])
        random = int(rng.choice([1, 2, 4], k, replace=False).sum())
        margin = q[:, i, y] - np.delete(q[:, i], y, axis=1).max(1)
        info = np.flatnonzero(ok)[np.abs(margin[ok]).argmin()]
        rows.append(
            {
                "failure": codes == f,
                "verified": codes == r["verified"],
                "contrast": codes == r["contrast"],
                "info": codes == info,
                "mean": ok,
                "random": region(random),
                "approx": region(approx),
                "oracle": region(0),
            }
        )
    return {k: torch.tensor(np.stack([r[k] for r in rows])) for k in rows[0]}


def interaction(z: torch.Tensor) -> torch.Tensor:
    # All six square faces of the three-bit code cube
    a = z.reshape(-1, 2, 2, 2, z.shape[-1])
    return torch.stack(
        [a.diff(dim=i).diff(dim=j).square().mean() for i, j in ((1, 2), (1, 3), (2, 3))]
    ).mean()
