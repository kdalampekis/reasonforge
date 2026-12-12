# Reproducing the geometry and evidence studies

Use Python 3.12, uv and a POSIX host with a local Git checkout. First reproduce [P3](p3-reproduction.md) or use the frozen local parent campaigns. No new downloads are needed if training IDX files are cached. The scikit-learn digits dataset is bundled. The previous manifests identify exact run code. A changed source tree can invalidate an older runner's resume check. Use a clean directory for reproduction and keep the original evidence.

The following is the dependency order. Some programs intentionally skip completed records or regenerate tables. Run them in a separate checkout if comparing outputs.

```sh
uv sync --locked --python 3.12
uv run --offline python scripts/revisit.py
uv run --offline python scripts/geometry_study.py
uv run --offline python scripts/retry_head.py
uv run --offline python scripts/balanced_head.py
uv run --offline python scripts/fiber_certificate.py
uv run --offline python scripts/dual.py
uv run --offline python scripts/patch_study.py
uv run --offline python scripts/patch_study.py --controls
uv run --offline python scripts/blind_probe.py
uv run --offline python -m reasonforge.lab.operators
uv run --offline python scripts/check_next.py
uv run --offline python scripts/next_tables.py
uv run --offline ruff check src scripts tests
uv run --offline ruff format --check src scripts tests
uv run --offline mypy src scripts --explicit-package-bases
uv run --offline pytest -q
```

The default operator run is a single-round comparison on seed 11. An optional `--config` accepts the [Budget schema](../results/next/contracts.json). A process-local provider receives only frozen development summaries and can propose a tuple of named methods. The trusted coordinator issues role-scoped Request objects. Arbitrary Python providers would run with host privileges, so keep remote model responses behind a trusted parsing adapter. Do not give a language model a filesystem, Laboratory object or arbitrary execution capability. No paid provider runs in these commands.

| Artifact root under artifacts | Contents |
|---|---|
| geometry_v2/SEED | Parent analysis, active constraints, gradient profiles, ablations, 30 child state dictionaries, training curves and compressed Boolean partitions |
| patch_v2 and patch_controls | Original source IDs, selected code for each intervention, exact logit numerators and float predictions, state dictionaries and 8×500 development prediction arrays |
| blind_v2 | Per-fixture checkpoints, reason coordinates, occlusion rankings, edit outcomes and native digit shift records |
| operators_v1/RUN_HASH | SQLite and JSONL tool events, typed candidate configs, traces, model files, comparison and summary |

[Checksums](../results/next/hashes.json) cover local manifests, selected arrays and event logs. Model hashes appear in individual manifests and versioned tables. Checkpoint reconstruction uses CPU state dictionaries loaded with weights_only. All measurements are fixed-split development or descriptive synthetic censuses. Do not feed retrospective partitions to adaptive training. Clock values, serialization and solver timeouts can vary. The human report interprets the frozen run and is not overwritten by the table generator.

## Decision conventions

D0 bit i is the i-th least significant bit of the row number. In geometry archives category 0 is stable correct, 1 corrupted, 2 improved, 3 retained error. Each row of reasons stores assignment, prior mask, new mask. A set bit means equality to the assignment. The greedy reasons are inclusion-minimal for the finite model. A protected contextual rule only needs to be semantically correct and sufficient; it need not be a prime.

For patch archives the first axis of numerators is the code 0 through 7. Codes use little-endian patch bits. A verified mask is aligned XOR edited. An entry is sufficient for the reversed class when every code matching the reversed values on that mask has that class. The formal domain fixes the image interior. CNN convolution is integer window multiplication, ReLU clamps at zero and 2×2 average pooling sums numerators and multiplies the denominator by four. Each affine layer multiplies the denominator by 256. Input denominator is 255. The arithmetic checker refuses unsupported operations and checks accumulator bounds. Predictions break ties by lowest class index.

For a [dual record](../results/next/dual.json) with status INFEASIBLE_WITHIN_CAP the stored integers A and b encode necessary inequalities Aδ ≤ b. Parse the rational weights with fractions.Fraction. Check nonnegativity and yᵀb + 4096‖Aᵀy‖∞ < 0 using exact arithmetic. The validate function in scripts/dual.py checks this inequality. Reconstruct A and b from the indicated parent for full binding to the model. The numerical LP only suggests support. The certificate certifies infeasibility under the stated cap and frozen feature representation.
