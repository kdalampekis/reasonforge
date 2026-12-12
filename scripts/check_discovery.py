"""Recompute acquisition labels, intervention decisions and exact expansion witnesses."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from geometry_study import load_case
from transfer import admissions

from reasonforge.core import bits, digest
from reasonforge.data import world
from reasonforge.lab.operators import checked_summary
from reasonforge.memory import atomic
from reasonforge.probability import circuits as pc
from reasonforge.probability.learning import PairCircuit
from reasonforge.regions.feasibility import replay, validate_hull
from reasonforge.solver import exact
from reasonforge.training import network, quantize


def read(p):
    return json.loads(Path(p).read_text())


def check_acquisition(root, task, seed):
    path = Path("artifacts") / root / f"{task}_{seed}"
    d = read(path / "done.json")
    t = np.load(path / "inputs.npz")
    raw = bits(14)
    x = raw[:, t["perm"]]
    y = (
        raw[:, 8]
        if task == "marker"
        else (
            ((np.arange(len(raw)) & 3) == 3) | ((np.arange(len(raw)) & 12) == 12)
        ).astype(int)
    )
    split = world("D0").split[np.arange(len(raw)) % 256]
    assert np.all(split[t["train"]] == "train")
    net = network(14, seed)

    def evaluate(file, sha):
        assert digest(file.read_bytes()) == sha
        net.load_state_dict(torch.load(file, weights_only=True))
        return exact(x, quantize(net)).argmax(1)

    old = evaluate(path / "parent.pt", d["parent"])
    assert np.array_equal(old, t["old"])
    assert np.all(split[t["centers"]] == "repair")
    for r in d["rows"]:
        method = r["method"]
        log = read(path / f"{method}.json")
        filename = path / f"{method}_{r['budget']}.pt"
        p = evaluate(filename, r["sha"])
        assert np.array_equal(p, np.load(filename.with_suffix(".npy")))
        assert sum(row[4] for row in log["events"][: r["budget"]]) == r["hits"]
        if r["budget"] == 4:
            continue
        for i, (a, b, mask, valid, hit) in enumerate(log["events"]):
            assert a == t["centers"][i] and old[a] == y[a]
            assert np.array_equal(x[a] ^ x[b], raw[mask]) and 1 <= mask.bit_count() <= 3
            assert valid == bool(
                np.array_equal(raw[a, :8], raw[b, :8]) and y[b] == y[a]
            )
            assert hit == bool(valid and old[b] != y[b])
        for center, ball, (keep, minimal) in zip(t["centers"], t["ball"], log["proof"]):
            masks = (x[ball] ^ x[center]) @ (1 << np.arange(14))
            bad = set(map(int, masks[old[ball] != old[center]]))
            assert all(k & keep for k in bad)
            assert all(
                any(k & keep == 1 << i for k in bad) for i in range(14) if keep >> i & 1
            )
            assert set(minimal) == {
                k for k in bad if not any(m != k and m & k == m for m in bad)
            }


def check_layers(c, record):
    seed = c.seed
    path = Path(f"artifacts/diagnosis_v4/{seed}")
    data = read(path / "done.json")
    X = c.d.X
    ids = data["rows"]
    req = {i: int(c.d.y[i]) for i in ids}
    h = exact(X, quantize(c.parent)[:2]).clip(min=0)
    h1 = exact(X, quantize(c.parent)[:1]).clip(min=0)[ids]
    a = np.column_stack((h1, np.full(len(ids), 256))).astype(object) * (
        2 * c.d.y[ids, None] - 1
    )
    for den, b in zip((100, 10), record["margin"]):
        if "weights" in b:
            assert (
                sum(map(abs, b["weights"])) == b["norm"]
                and min(a @ b["weights"]) * den >= 256 * b["norm"]
            )
        else:
            w = [b["dual"].get(str(i), 0) for i in range(len(ids))]
            assert sum(w) > 0 and min(w) >= 0 and max(abs(a.T @ w)) * den < 256 * sum(w)
    for ext in record["extensions"]:
        k = ext["k"]
        aug = np.column_stack((h, X[:, k] * X[:, k + 1]))
        assert replay(aug, req, c.g, ext["chain"]) == ext["status"]
        if ext["status"] == "UNKNOWN":
            assert seed == 11 and k == 2
            labels = req.copy()
            for e in ext["chain"]:
                labels.update(
                    dict.fromkeys(c.g[e["group"]].tolist(), 1 - e["excluded"])
                )
            branches = read("results/discovery/branches.json")
            assert {tuple(r["bits"]) for r in branches} == {
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
            }
            for branch in branches:
                known = labels.copy()
                for idx, v in zip((3, 12), branch["bits"]):
                    known.update(dict.fromkeys(c.g[idx].tolist(), v))
                if "weights" in branch:
                    scores = (
                        np.column_stack((aug, np.ones(len(X), int))).astype(object)
                        @ branch["weights"]
                    )
                    assert all((scores[j] > 0) == b for j, b in known.items())
                    print("one-feature witness", sum((scores > 0) != c.d.y), "errors")
                else:
                    assert validate_hull(aug, known, branch["hull"])
    for model in data["models"]:
        file = path / (model["method"] + ".pt")
        assert digest(file.read_bytes()) == model["sha"]
        net = network(12, seed)
        net.load_state_dict(torch.load(file, weights_only=True))
        p = exact(X, quantize(net)).argmax(1)
        assert int((p[ids] != c.d.y[ids]).sum()) == model["errors"]
    path = Path(f"artifacts/gates_v4/{seed}")
    pred = np.load(path / "decisions.npz")["pred"]
    w = quantize(c.parent)
    for mask in range(256):
        a = exact(X, w[:1]).clip(min=0)
        for i in range(4):
            if mask >> i & 1:
                a[:, i] = 0
        b = (a @ w[1][0].T + 256 * w[1][1]).clip(min=0)
        for i in range(4):
            if mask >> (4 + i) & 1:
                b[:, i] = 0
        assert np.array_equal((b @ w[2][0].T + 65536 * w[2][1]).argmax(1), pred[mask])


def check_pr(c):
    root = Path(f"artifacts/probability_v1/{c.seed}")
    d = read(root / "done.json")
    for r in d["priors"]:
        short = r["short"]
        j = c.target.sample
        weight = np.ones(4096, int)
        if r["prior"] != "uniform":
            target = c.d.y if r["prior"] == "aligned" else 1 - c.d.y
            weight[c.d.codes == 7 * target] += 20
        idx = (c.d.X[:, short["fixed"]] == c.d.X[j, short["fixed"]]).all(1)
        assert (
            Fraction(
                int(weight[idx & (c.old == c.old[j])].sum()), int(weight[idx].sum())
            )
            == Fraction(short["probability"])
            >= Fraction(19, 20)
        )
        dist = pc.learn_psdd(pc.compile_sdd(np.ones(4096, int)), weight)
        conditioned = pc.restrict(dist, c.old != c.old[j])
        assert conditioned is not None
        e = {i: int(c.d.X[j, i]) for i in c.target.fixed}
        assert (
            pc.reason_coverage(dist, e) > 0
            and pc.reason_coverage(conditioned[0], e) == 0
        )
        for a in r["reasons"]:
            s = a["fixed"]
            g = (c.d.X[:, s] == c.d.X[a["sample"], s]).all(1)
            assert np.all(c.old[g] == a["label"])
            assert (
                Fraction(a["gap"]) * Fraction(a["coverage"])
                == Fraction(int(weight[g & (c.old != c.d.y)].sum()), int(weight.sum()))
                == Fraction(a["risk"])
            )
    for trial in d["trials"]:
        task = trial["task"]
        domain = c.d if task == "D0" else admissions()
        old = (
            c.old
            if task == "D0"
            else np.load(f"artifacts/transfer_v3/admissions_{c.seed}/parent.npy")
        )
        for model in trial["models"]:
            path = root / f"{task}_{model['kind']}_{model['method']}.pt"
            assert digest(path.read_bytes()) == model["sha"]
            x = torch.tensor(
                domain.X
                if model["kind"] == "circuit"
                else np.column_stack((domain.X, old))
            )
            net = PairCircuit(x.shape[1])
            net.load_state_dict(torch.load(path, weights_only=True))
            pred = net(x).argmax(1).numpy()
            m = domain.split == "dev"
            assert (pred[m] == domain.y[m]).mean() == model["accuracy"]


def main() -> None:
    torch.set_num_threads(1)
    for record in read("results/discovery/expansion.json"):
        seed = record["seed"]
        c = load_case(seed)
        for root in ("acquire_v4", "filtered_v4"):
            for task in ("majority", "marker", "parity"):
                check_acquisition(root, task, seed)
        check_layers(c, record)
        check_pr(c)
        directory = Path(f"artifacts/prob_controls_v1/{seed}")
        dev = c.d.split == "dev"
        for row in read(directory / "done.json")["rows"]:
            for key, sha in zip(("mlp", "ac"), row["hashes"], strict=True):
                file = directory / f"{row['method']}_{key}.pt"
                assert digest(file.read_bytes()) == sha
                state = torch.load(file, weights_only=True)
                if key == "ac":
                    circuit = PairCircuit(12)
                    circuit.load_state_dict(state)
                    p = circuit(c.X).argmax(1).numpy()
                    assert (p[dev] == c.d.y[dev]).mean() == row["accuracy"]
                else:
                    mlp = network(12, seed)
                    mlp.load_state_dict(state)
                    p = exact(c.d.X, quantize(mlp)).argmax(1)
                    assert (p[dev] == c.d.y[dev]).mean() == row["mlp"]
        print(seed, "verified", flush=True)
    for r in read("results/discovery/scientist.json")["records"]:
        path = Path(f"artifacts/scientist_v4/{r['policy']}/{r['seed']}/summary.json")
        assert checked_summary(path).model_dump(mode="json") == r["ranking"]
    roots = [
        "acquire_v4",
        "filtered_v4",
        "diagnosis_v4",
        "native_v4",
        "gates_v4",
        "scientist_v4",
        "probability_v1",
        "prob_controls_v1",
    ]
    files = [
        f
        for name in roots
        for f in (Path("artifacts") / name).rglob("*")
        if f.suffix in (".pt", ".json", ".jsonl", ".npz", ".npy")
    ]
    atomic(
        Path("results/discovery/hashes.json"),
        {str(f): digest(f.read_bytes()) for f in files},
    )
    print(len(files))


if __name__ == "__main__":
    main()
