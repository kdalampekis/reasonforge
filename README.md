# ReasonForge

[Scientific synthesis and claims audit](docs/scientific-synthesis.md) · [Decision 043 closed after Stage A](docs/decisions/043-closure.md)

The experimental program is paused. Stage B and Stage C remain unauthorized. Both paid campaigns remain disabled.

[Counterexample interactions and Stage A stop decision](results/interaction/report.md) · [Preregistration](docs/decisions/043-conditional-utility.md) · [Replay](docs/interaction-reproduction.md)

[Prospective utility prediction and joint repair](results/utility/report.md) · [Replay](docs/utility-reproduction.md)

[Paired repair mechanism study](results/mechanism/report.md) · [Reproduction and campaign decision](docs/mechanism-reproduction.md)

[Minimality, repair and adaptive agents](results/depth/report.md) · [Reproduction and bounded smoke proposal](docs/depth-reproduction.md)

[Blind discovery, distribution shift and agent robustness](results/iteration/report.md) · [Reproduction and stronger-model proposal](docs/iteration-reproduction.md)

[Integrated experiments and real RGB results](results/integration/report.md) · [Local campaign and reproduction](docs/integration-reproduction.md) · [Experiment register](docs/experiment_catalog.md)

[Discovery and probabilistic experiments](results/discovery/report.md) · [Probability tools](docs/probability.md) · [Offline reproduction](docs/discovery-reproduction.md)

[Measured pilot](results/pilot/report.md) · [Progress ledger](docs/progress.md) · [Original research program](docs/architecture.md) · [Pilot protocol](docs/decisions/001-pilot.md)

ReasonForge trains classifiers, searches for sufficient reasons, constructs independently checked semantic counterexamples and compares repairs from a common parent. The offline benchmark includes deterministic policies and a local language model choosing typed tool actions. Only the mathematical and training tools supply outcomes. Official evaluation data stays outside the experiments.

[Region and feasibility experiments](results/regions/report.md) · [Reproduction](docs/regions-reproduction.md) · [Roadmap status](docs/experiment_catalog.md)

## Local reproduction

From this Git checkout, use Python 3.12 and uv on a POSIX host. Dependency installation may require network access. Experiments need no downloads, API keys or GPU.

```sh
uv sync --locked --python 3.12
uv run --offline reasonforge fixture
uv run --offline pytest -q
uv run --offline reasonforge run --config configs/smoke.json
uv run --offline reasonforge run --config configs/pilot.json
uv run --offline python scripts/audit.py
uv run --offline python scripts/replicate.py
uv run --offline python scripts/redundancy.py
uv run --offline python scripts/head.py
uv run --offline python scripts/report.py
```

Run the report in a separate clean checkout to compare a fresh run with the committed results. It writes to results/pilot. The head script stores traces in artifacts/head_v1. Versioned traces under results/head and stdout logs are the original run. Timing, file serialization and solver timeouts may vary. The replication script checks seed 11 in a separate campaign. It skips completed work on repeat calls.

A campaign ID identifies a frozen config, environment, source snapshot and lock. The main runner locks per campaign, verifies completed trial hashes on resume and archives incomplete folders on retry. Use a new ID for changed pilot settings. F2 and I12 are separate research scripts with fixed output roots, intended for fresh checkouts.

## Inspect the evidence

Under `artifacts/pilot_v1/D0_planted_11/`, inspect:

- `evidence.json` for the instance, fixed coordinates, independent semantic edits, failed attempts and proof calls
- `splits.npz` for row indices into the versioned generator
- `I0.pt` through `I6.pt` for PyTorch state dictionaries when eligible, and corresponding JSON for optimization curves, target queries and evaluation
- `done.json`, `events.jsonl` and `memory.db` for hashes, lineage, outcomes and transitions

Reconstruct with `training.network`, load local state with weights_only=True, then apply `training.quantize` and `solver.exact`. [Replay code](scripts/audit.py) documents all steps. The finite decision function and the float training network are distinct. See [semantics](docs/theory.md).

The original research scope, all experiment IDs, and references remain in §§8–16 of the architecture. P3 is underway. Agent providers, sealed evaluation, real datasets and dashboard remain future stages.

## P3 research release

Read the [P3 research report](results/p3/report.md), [paired comparisons](results/p3/tables.md) and [reproduction guide](docs/p3-reproduction.md). The expanded study covers multi-reason, iterative, complete, dependency, influence, constrained and hybrid repairs, decision-by-decision audits, MNIST and Fashion-MNIST. The offline pilot above remains unchanged. P3 image experiments require the separate training-only dataset fetch described in the guide.

## Repair geometry and offline operator pilot

- [Research findings, counterexamples and proof boundaries](results/next/report.md)
- [All measured comparisons](results/next/tables.md) and [experiment status](docs/experiment_catalog.md)
- [Reproduction and evidence guide](docs/next-reproduction.md)

With the original D0 pilot artifacts present, run `uv run --offline python -m reasonforge.lab.operators` to execute the bounded deterministic policy. It validates evidence, trains real candidates, evaluates on development sources and resumes completed results with hash checks. No API key or agent subscription is required.
