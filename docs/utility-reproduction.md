# Prospective selection replay

[Protocol](decisions/042-prospective.md) · [Results](../results/utility/report.md)

Decision 042 was committed as `00fc07b` before collection. Development freeze `043d5c9` preceded transfer. Transfer freeze `09ce9b0` preceded scoring. Primary freeze `f6363cb` preceded isolated transfer repairs. Git records local ordering. There is no external registration or independent replication.

From the repository root with locked dependencies cached, regenerate the figure and descriptive JSON and check primary effects, p values, decisions and interval estimates against the committed source arrays.

```sh
rtk proxy uv run --offline python scripts/utility_summary.py
rtk proxy uv run --offline pytest -q
```

Rows in `results/utility/by_source.npz` follow policies.csv, then correlated, asymmetric and aligned, then the 112 source IDs in the sources array. All numerical accuracy fields in the CSV are fractions. Candidate indices in singletons.csv restart per parent. Reconstruct the choices from those rows using the seeded keys. The predictor and environment are in selector.json. The local checkpoints live in artifacts/utility_v9. To verify their hashes on the original machine run

```sh
rtk proxy uv run --offline python -c 'import sys; sys.path.insert(0,"scripts"); from utility_verify import check_seal; from utility_train import verify,OUT; from iteration_audit import read; check_seal("transfer"); verify(read(OUT/"diagnostic_hashes.json"))'
```

For a fresh replay use an isolated copy of the same code and lockfile with empty results/utility and artifacts/utility_v9 paths. Retain the original directories. One way to prepare the copy from a committed checkout is

```sh
replay=$(rtk proxy mktemp -d)
rtk proxy git archive HEAD -- . ':(exclude)results/utility' ':(exclude)artifacts' | rtk proxy tar -x -C "$replay"
```

Run the following inside that copy with assertions enabled. The scripts refuse to replace frozen stages. Timing fields and consequently some digests change across runs. Compare chosen indices, predictions and scores. The recorded environment used Python 3.12.12, NumPy 2.5.5 and Torch 2.15.0 on arm64 macOS CPU.

```sh
rtk proxy uv run --offline python scripts/utility_train.py development
rtk proxy uv run --offline python scripts/utility_verify.py development
rtk proxy uv run --offline python scripts/utility_train.py transfer
rtk proxy uv run --offline python scripts/utility_verify.py transfer
rtk proxy uv run --offline python scripts/utility_score.py
rtk proxy uv run --offline python scripts/utility_diagnostics.py
rtk proxy uv run --offline python scripts/utility_summary.py
```

The verifier uses a second integer forward pass, truth formula and proper-subset checks. It replays development scores and solves the penalized regression independently. The scoring script checks transfer distribution weights by grouping completions into majority-code cells. These checks share inputs and implementation components. They do not certify scientific generalization. No external services, vision data or API credentials are involved.
