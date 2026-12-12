# P3 reproduction and inspection

[Research report](../results/p3/report.md) • [Protocol and scope](decisions/006-strategies.md) • [Coverage](decisions/005-coverage.md) • [Follow-ups](decisions/007-followup.md)

## Execution

Use a fresh Git checkout and Python 3.12 with the repository lock to reproduce. The original local checkout already holds the frozen campaigns under artifacts. Use the original checkout for historical audit and a separate checkout for regeneration. Scripts generate summaries under results/p3. Preserve those files before comparing a new run. No credentials or external training services are used.

```sh
uv sync --locked --python 3.12
uv run --offline pytest -q
uv run --offline reasonforge run --config configs/pilot.json
uv run --offline python scripts/redundancy.py
uv run --offline python scripts/head.py
uv run --offline python scripts/forensics.py
uv run --offline python scripts/coverage.py
uv run --offline python scripts/strategies.py
uv run --offline python scripts/decision_audit.py
uv run --offline python scripts/alignment.py
uv run --offline python scripts/budgets.py
uv run --offline python scripts/ablate_codes.py
uv run python scripts/fetch_idx.py
uv run --offline python scripts/images.py
uv run --offline python scripts/image_audit.py
uv run --offline python scripts/p3_validate.py
uv run --offline python scripts/p3_tables.py
```

The forensic script is a snapshot regression check, including the historical count of seven timeouts. A fresh solver run can produce a different count. Run that script on original artifacts to investigate the original records. The remaining scripts do not depend on its output. Solver timeouts, model serialization and numerical kernels can vary by machine. The v1 report narrative is tied to this run. The table generator only refreshes numerical tables, plots and CSV files. Some follow-up scripts skip existing completed records without rechecking their source hashes. Always start a new experiment in a fresh directory and register changes first.

The only external dataset fetch uses fixed training IDX filenames with embedded checksum checks from the [MNIST mirror](https://ossci-datasets.s3.amazonaws.com/mnist/) and [Fashion-MNIST upstream repository](https://github.com/zalandoresearch/fashion-mnist). See [SHA-256 records](../results/p3/data.log). Files remain local under data. Both training files contain 60,000 examples per dataset. Exact images are deduplicated before splitting. No official test data is requested. Preserve original data attribution and consult upstream terms before redistribution. No dataset license grant is assumed.

## Artifact map

| Local path under artifacts | Content |
|---|---|
| pilot_v1 and f2_v1 | Original parents, source draws, prior discovery outputs and historical candidates |
| strategies_v1/manifest.json | Machine, source checksums and commit |
| strategies_v1/D0_11/inputs.json | Eight sample-specific reasons, complete local family, edited rows, paired flips, influence scores and selections |
| strategies_v1/D0_11/multi.json | Per-update CE, auxiliary loss, gradient norm, target witness, pair counts, dev metrics, family results and new reason |
| strategies_v1/*/done.json | File hashes and evaluation rows. The table or quantized neural function is stored as a binary label array in arm.npy |
| decision_audit_v1 | Complete D0 partitions and changed-row reasons. Keep strictly outside training and agent tools |
| align_v1 and coverage_v1 | Rule constraints, classifiers, exact local families and box outcomes |
| budget_v1 | F2 source counts, unique training rows, curves, checkpoints and metrics |
| images_v1 | Source manifests, raw state dictionaries, results and replay arrays. Crop uses base weights with all codes mapped to zero |
| image_audit_v1 | Exact patch masks, integer predictions and float disagreements for planted MLPs plus replay records for both models |

Capped integer-head CEGIS stores a feasible update as a vector relative to the original dyadic parent. Apply the most recent step with OPTIMAL in the trace to the second output row and bias. If the next solve timed out or failed this earlier point remains an incumbent, never a certificate of the larger problem. Projection is a finite lookup classifier. Use its label table directly.

## Inspect a changed decision

```python
import numpy as np
a = np.load("artifacts/decision_audit_v1/D0_11_multi.npz")
corrupt = np.flatnonzero(a["partition"] == 1)
improved = np.flatnonzero(a["partition"] == 2)
retained = np.flatnonzero(a["partition"] == 3)
row, before, after = a["reasons"][0]
for mask in (before, after):
    fixed = {i: (int(row) >> i) & 1 for i in range(12) if (int(mask) >> i) & 1}
    print(int(row), fixed)
```

Assignment ID j has bit i equal to (j >> i) & 1. Category 0 is retained correct. Changed explanations are greedy deletion in ascending bit order, certified by intersecting sets of opposite-label rows packed as integers. Deletion preserves sufficiency once every opposite row is excluded. Any retained literal had a counterexample when tested, which remains valid as later constraints are removed. This gives inclusion-minimality. Global minimum is a separate query. For D2 a mask is over three patch groups only. Bit j set means code bit j must remain zero. The reported minimum is relative to the fixed interior and eight codes, with the first mask in size order retained in ties.

## Trusted tool boundaries

- Discovery receives selected repair draws and finite predictions. Generic R0/R2 extraction does not inspect planted code indices. Oracle-access methods use known same-source variability or group labels. All training examples inherit train or repair IDs. I11 sees the full finite parent function, with truth constraints only for selected repair rows. E3 is a separately disclosed synthetic oracle specification.
- The decision audit runs only after the candidates are frozen. No model fitter reads decision_audit_v1 or uses the full-domain partitions for selection. The partition is descriptive and must remain excluded from scientific memory for adaptive training. The original sealed split is never used for a tuning score.
- The F2 budget sweep uses the entire **repair** error pool having a correct same-source alternative. It is not restricted to eight explanations. I9 uses the last-margin Hessian of the mean training CE and a .01 diagonal shift, scored against the mean repair gradient. The influence approximation is evaluated by actual upweighting.
- No service, dashboard or agent is authorized to mutate proof fields. These scripts are local research tools. The future role-based service, provider integration and sealed evaluation are separate stages.
