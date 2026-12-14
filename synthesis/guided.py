"""Exact lazy row generation. Original model predictions never imply semantic truth."""

import json
import time

import numpy as np

from internal.domain import SEEDS
from learning.formal import reasons
from synthesis.model import OLD, ROOT, decisions, load, native, replay_mask, save

POLICIES = ["direct", "point", "near", "sufficient", "complete", "contrast", "hybrid"]


def requests(seed, A):
    err = A[:, 0] < 0
    old = OLD / str(seed)
    code = json.loads((old / "log.json").read_text())["caps"]["0"]
    fixed = A[:, 0] + A[:, 1:] @ ((code >> np.arange(16)) & 1) >= 0
    initial = np.flatnonzero(err)[0]
    control = np.flatnonzero(err & fixed)[0]
    return {"first": int(initial), "control": int(control)}


def reference(seed, goal, A):
    # Independent LR-05 damage census restricts the candidate universe for auditing only.
    ids = np.flatnonzero(np.load(OLD / str(seed) / "frontier.npz")["damaged"] == 0)
    ok = ids[A[goal, 0] + ((ids[:, None] >> np.arange(16)) & 1) @ A[goal, 1:] >= 0]
    if not len(ok):
        return {
            "optimum": -1,
            "feasible": [],
            "minimal": None,
            "minimum": None,
            "necessary": None,
            "incompatible": None,
        }
    k = np.bitwise_count(ok)
    ties = ok[k == k.min()]
    minimal = [int(i) for i in ok if not np.any(((ok & i) == ok) & (ok != i))]
    cuts = (ok[:, None] >> np.arange(16)) & 1
    both = cuts.T @ cuts
    allowed = cuts.any(0)
    conflict = np.argwhere(np.triu((both == 0) & allowed[:, None] & allowed, 1))
    return {
        "optimum": int(ties[0]),
        "feasible": ok.tolist(),
        "minimal": minimal,
        "minimum": ties.tolist(),
        "necessary": np.flatnonzero(cuts.all(0)).tolist(),
        "incompatible": conflict.tolist(),
    }


def feedback(mode, p, w):
    j = w % 256
    local = w - j + np.arange(256)
    edit = np.arange(256) ^ j
    if mode == "point":
        return np.array([w]), [], []
    if mode == "near":
        return local[np.bitwise_count(edit) <= 1], [], []
    s, n = reasons(p[local], j)
    select = edit == 0
    if mode in ["complete", "hybrid", "sufficient"]:
        terms = s[:1] if mode == "sufficient" else s
        select |= ((edit[:, None] & terms) == 0).any(1)
        assert (p[local[select]] == p[w]).all()
    if mode in ["contrast", "hybrid"]:
        select |= np.isin(edit, n)
    return local[select], s, n


def solve(run, A, y, goal, mode, trace=False):
    start = time.perf_counter_ns()
    required = A[:, 0] >= 0
    required[goal] = True
    active = required.copy() if mode == "direct" else np.zeros(len(A), bool)
    active[goal] = True
    history = []
    calls = verified = rows = nodes = 0
    while True:
        calls += 1
        matrix = A[active]
        rows += len(matrix)
        mask, _, _, stats = run(matrix)
        nodes += int(stats[0])
        if mask == -1:
            break
        verified += 1
        p = decisions(A, mask, y)
        miss = (p != y) & required
        if not miss.any():
            break
        w = int(np.flatnonzero(miss)[0])
        candidates, s, n = feedback(mode, p, w)
        add = candidates[required[candidates] & ~active[candidates]]
        assert w in add
        active[add] = True
        if trace:
            history.append(
                {"mask": mask, "w": w, "added": add.tolist(), "terms": s, "clauses": n}
            )
    elapsed = time.perf_counter_ns() - start
    return {
        "mask": mask,
        "calls": calls,
        "verified": verified,
        "rows": rows,
        "distinct": int(active.sum()),
        "nodes": nodes,
        "ns": elapsed,
    }, history


def certificate(A, goal, events):
    codes = np.arange(65536)
    bits = (codes[:, None] >> np.arange(16)) & 1

    def accept(i):
        return A[i, 0] + bits @ A[i, 1:] >= 0

    alive = accept(goal)
    rows = []
    for e in events:
        w = e["w"]
        before = int(alive.sum())
        point = alive & accept(w)
        assert alive[e["mask"]] and not point[e["mask"]]
        alive = point.copy()
        for j in e["added"]:
            if j != w:
                alive &= accept(j)
        rows.append(
            {
                "mask": e["mask"],
                "before": before,
                "pointRemoved": before - int(point.sum()),
                "extraRemoved": int(point.sum() - alive.sum()),
                "remaining": int(alive.sum()),
            }
        )
    return rows


def main():
    assert (ROOT / "A_passed").exists()
    run = native()
    rng = np.random.default_rng(10600)
    variants = []
    records = []
    certs: list[dict] = []
    timing = []
    for seed in SEEDS:
        d = ROOT / f"{seed}-16"
        m, X, y, A = load(seed)
        detailed = {}
        for kind, goal in requests(seed, A).items():
            key = {"seed": seed, "kind": kind, "goal": goal}
            ref = reference(seed, goal, A)
            if kind == "control":
                assert ref["optimum"] >= 0
            variants.append(
                dict(
                    **key,
                    mask=ref["optimum"],
                    **{
                        k: len(ref[k]) if ref[k] is not None else "undefined"
                        for k in (
                            "feasible",
                            "minimal",
                            "minimum",
                            "necessary",
                            "incompatible",
                        )
                    },
                )
            )
            detailed[kind] = {"reference": ref, "goal": goal}
            warm = {}
            for mode in POLICIES:
                result, events = solve(run, A, y, goal, mode, True)
                assert result["mask"] == ref["optimum"]
                for event in events:
                    pred = replay_mask(m, X, y, A, event["mask"])
                    assert pred[event["w"]] != y[event["w"]]
                if result["mask"] >= 0:
                    p = replay_mask(m, X, y, A, result["mask"])
                    assert (
                        p[goal] == y[goal]
                        and (p[A[:, 0] >= 0] == y[A[:, 0] >= 0]).all()
                    )
                if mode == "complete":
                    certs.extend(
                        dict(**key, step=j, **r)
                        for j, r in enumerate(certificate(A, goal, events))
                    )
                detailed[kind][mode] = events
                warm[mode] = result
            samples: dict[str, list[int]] = {mode: [] for mode in POLICIES}
            for repeat in range(11):
                for slot, mode in enumerate(rng.permutation(POLICIES).tolist()):
                    v, _ = solve(run, A, y, goal, mode)
                    assert all(v[k] == n for k, n in warm[mode].items() if k != "ns")
                    samples[mode].append(v["ns"])
                    timing.append(
                        dict(**key, repeat=repeat, slot=slot, mode=mode, ns=v["ns"])
                    )
            for mode, h in samples.items():
                v = warm[mode].copy()
                del v["ns"]
                q = np.percentile(h, [25, 50, 75]) / 1000
                records.append(
                    dict(**key, mode=mode, **v, lowUS=q[0], medianUS=q[1], highUS=q[2])
                )
        (d / "reason.json").write_text(json.dumps(detailed))
    for name, table in [
        ("minimal", variants),
        ("methods", records),
        ("feedback", certs),
        ("timings", timing),
    ]:
        save(name, table)
    return records


def gate(records):
    rows = []
    for law, start in [("switch", 10101), ("andor", 10109)]:

        def values(mode, k, start=start):
            return np.array(
                [
                    sum(
                        float(r[k])
                        for r in records
                        if int(r["seed"]) == s and r["mode"] == mode
                    )
                    for s in range(start, start + 8)
                ]
            )

        def compare(mode, k, values=values):
            a = values("complete", k)
            b = values(mode, k)
            return float(np.median(a / b)), int((a < b).sum())

        t, nt = compare("direct", "medianUS")
        r, nr = compare("direct", "distinct")
        pt, _ = compare("point", "medianUS")
        pr, _ = compare("point", "distinct")
        accepted = (t <= 0.8 and nt >= 6 and pt < 1) or (
            r <= 0.8 and nr >= 6 and t <= 1 and pr < 1
        )
        rows.append(
            {
                "law": law,
                "timeRatio": t,
                "timeWins": nt,
                "rowRatio": r,
                "rowWins": nr,
                "pointTime": pt,
                "pointRows": pr,
                "passed": accepted,
            }
        )
    return rows


if __name__ == "__main__":
    save("gates", gate(main()))
