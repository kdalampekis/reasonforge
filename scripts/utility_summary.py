"""Rebuild descriptive diagnostics and paired interval figure from released files."""

import csv
from pathlib import Path

import matplotlib
import numpy as np
from iteration_audit import read
from mechanism_audit import inference
from utility_score import CONTROLS, crossed, holm
from utility_train import OUT

from reasonforge.core import digest
from reasonforge.integration.utility import labels
from reasonforge.integration.utility import policies as choose
from reasonforge.memory import atomic

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def rows(name):
    with (OUT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def estimate(x):
    y = x.reshape(-1, 2).mean(1)
    samples = np.random.default_rng(390).choice(y, (50000, len(y))).mean(1)
    return [float(y.mean()), *np.quantile(samples, [0.025, 0.975]).tolist()]


def summarize():
    primary = read(OUT / "primary.json")
    assert primary["script"] == digest(
        Path(__file__).with_name("utility_score.py").read_bytes()
    )
    for k, f in [
        ("scores", "policies.csv"),
        ("per_source", "by_source.npz"),
        ("transfer", "transfer.json"),
    ]:
        assert primary[k] == digest((OUT / f).read_bytes())
    with np.load(OUT / "by_source.npz") as z:
        scores = z["scores"]
    arms = rows("policies")
    assert np.allclose(scores[:, :2].mean((1, 2)), [float(r["primary"]) for r in arms])
    matrices = {
        m: scores[[r["method"] == m for r in arms], :2]
        .reshape(20, 2, 2, 112)
        .mean((1, 2))
        for m in (*CONTROLS, "learned")
    }
    tests = []
    for m in CONTROLS:
        d = matrices["learned"] - matrices[m]
        tests.append({"crossed": crossed(d), **inference(d.mean(1))})
    assert holm(tests) == primary["success"]
    for t, old in zip(tests, primary["tests"], strict=True):
        for k, v in t.items():
            assert np.allclose(v, old[k], rtol=0, atol=1e-12)
    data = rows("diagnostics")
    samples = rows("singletons")
    policies = rows("policies")
    for i, r in enumerate(data):
        assert (int(r["seed"]), r["arch"]) == (
            401 + i // 2,
            ("original", "deep")[i % 2],
        )

    def column(k):
        return np.array([float(r[k]) for r in data])

    out = {"rho": estimate(column("rho")), "methods": {}}
    for method in (*CONTROLS, "learned"):
        coverage = []
        for r in data:
            group = [
                a for a in samples if (a["seed"], a["arch"]) == (r["seed"], r["arch"])
            ]
            plan = read_plan(r, group)
            indices = plan["choices"][method]
            chosen = [group[j] for j in indices]
            anchors = np.array([int(a["anchor"]) for a in chosen])
            assert np.isclose(
                np.mean([float(a["utility"]) for a in chosen]), float(r[method])
            )
            coverage.append([len(set(anchors)), len(set(labels(anchors))) == 2])
        arm = [r for r in policies if r["method"] == method]
        out["methods"][method] = {
            "coverage_and_two_class_fraction": np.mean(coverage, axis=0).tolist(),
            "singleton_pp": 100 * float(column(method).mean()),
            "singleton_difference_pp": estimate(
                100 * (column("learned") - column(method))
            ),
            "joint_accuracy": float(np.mean([float(r["primary"]) for r in arm])),
        }
    atomic(OUT / "descriptive.json", out)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3), layout="constrained", sharey=True)
    for ax, title, color, values in zip(
        axs,
        ["Individual repairs · diagnostic", "Joint repair · primary"],
        ["#116e71", "#573584"],
        [
            [out["methods"][m]["singleton_difference_pp"] for m in CONTROLS],
            [[100 * t[k] for k in ("effect", "lo", "hi")] for t in primary["tests"]],
        ],
        strict=True,
    ):
        ax.axvline(0, color="#586473", lw=1)
        for y, (v, l, h) in zip([2, 1, 0], values, strict=True):
            ax.plot([l, h], [y, y], lw=3, color=color)
            ax.scatter(v, y, s=52, color=color)
            ax.text(v, y + 0.21, f"{v:+.2f}", ha="center", color=color, weight="bold")
        ax.set(
            yticks=[2, 1, 0],
            yticklabels=["All verified", "Random eight", "Minimality first"],
            ylim=(-0.4, 2.6),
            xlim=(-6.3, 6.3),
            xticks=range(-6, 7, 2),
        )
        ax.set_title(title, loc="left", weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.grid(axis="x", alpha=0.18)
    fig.supxlabel(
        "Learned eight minus comparator in accuracy points  ·  95% paired seed intervals",
        fontsize=11,
    )
    fig.savefig(OUT / "comparison.png", dpi=170)
    plt.close(fig)


def read_plan(r, group):
    assert [int(a["index"]) for a in group] == list(range(len(group)))
    c = np.array([[int(a[k]) for k in ("anchor", "edit", "minimal")] for a in group])
    pred = np.array([float(a["predicted"]) for a in group])
    return {"choices": choose(c, pred, int(r["seed"]))}


if __name__ == "__main__":
    summarize()
