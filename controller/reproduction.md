# Offline replay and reproduction

Run at the repository root with the existing local environment. The archive was produced on macOS arm64 with PyTorch 2.15.0 and NumPy 2.5.5. No external data, APIs or credentials are needed. The local ignored artifacts must accompany the checkout for checkpoint replay.

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m controller.verify
.venv/bin/python -B -m pytest -q controller conflicts openworld acquisition mechanisms reuse emergence synthesis internal regional iterative transfer learning
```

Keep assertions enabled. Compare stdout to replay.txt. Replay loads 1,048 state dictionaries under artifacts/matched, checks predictions and metrics, verifies E2 neural terms against recomputation, checks E2 and E3 conflict witnesses and minimal corrections, rebuilds E3 decisions and compares the SHA-256 inventory. This uses shared primitives. It is an internal consistency check. The manifest covers raw arrays and models, the LR-16 audit and proof inputs, its sensitivity table and four new CSVs. Source, protocol, summary, graphic and report are versioned in Git.

## Regenerating from the LR-16 inputs

Only in a separate working copy, start with controller source files and protocols without generated CSVs, manifest or artifacts/matched. Retain conflicts/sensitivity.csv and artifacts/lr16/{seed}-{source}/audit.npz and proof.json for seeds 16001–16040 and clean/noise. See conflicts/reproduction.md for upstream requirements. Use the environment above.

```sh
.venv/bin/python -B -m controller.matched
.venv/bin/python -B -m controller.cycles
.venv/bin/python -B -m controller.decision
.venv/bin/python -B -m controller.analysis > controller/summary.txt
.venv/bin/python -B -m controller.verify --record > controller/replay.txt
```

The last command creates a separate inventory for the new copy. Compare paired outcomes and arrays to the original. Timing fields, serialization bytes and PDF metadata may differ. For local typesetting use Pandoc, Chrome and cached Playwright with `uv run --offline --with playwright --with pymupdf python -B controller/render.py`.

## Reading the results

- matched.csv has one row per task, source, feature rule and policy. Same means identical teaching targets to distance on the 48 pool inputs. Common is shared across eight rows.
- cycles.csv contains one row per task, policy and update, seeds 17001–17024. Wrong concerns the queried label. Bad and after count contradicted neural terms. Lost and fixed compare predictions with the preceding network. InitialLoss counts final-state regressions at each step against the original parent. Choice 0–3 follows extra, interaction, XOR and sensor, 4 denotes the base and −1 verified replay.
- decisions.csv reuses those 24 seeds with two histories. Time is shared per history. Expected excludes the bonus. A negative query index denotes no read. Prior measures the keep action.
- intervals.csv stores fractions. Multiply by 100 for percentage points. Rows preserve paired generation order. The two E3 histories share a task. The sign-flip, path and stratum summaries in replay.txt are supplementary checks after observation. No thresholds or routes were changed.
