# Evidence ledger · 13 December 2026

From LR-07 baseline 39a54c9. Protocol b7f9b42, implementation 518f271, probe and recoding lock 348c82c. LR-07 remained closed. This is a finite synthetic follow-up. Decisions about thresholds, seeds, rules, task order, data volumes and specific architecture interventions were made for this study. Offline CPU environment as in emergence/reproduction.md. No remote assets, APIs or external evaluation. The prior formal library is unchanged.

Run from the repository root with local artifacts available

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/ruff check reuse
.venv/bin/mypy reuse
.venv/bin/python -B -m pytest -q reuse emergence synthesis internal regional iterative transfer learning
.venv/bin/python -B -m reuse.verify
```

The manifest covers seven CSVs and 1,824 raw files. The verifier checks hash identity, reads both checkpoints per fit, checks paired-step counts, common expansion parents and matched sizes, recomputes final classifier errors and floors and checks probe counts. It does not independently retrain every downstream head. The 1,344 probe trajectories and 224 sequential runs are reproducible from the archived encoders and code. Individual probe weights were transient. crossings.tsv is derived from probe8.csv. It records the first observed 80% crossing per nested volume or unreached. Test readouts never select a model for training.

For a fresh replay use an isolated copy without artifacts/reuse or generated reuse CSVs, retaining the existing LR-07 evidence. After the environment exports run

```sh
.venv/bin/python -B -m reuse.run audit 8 9
.venv/bin/python -B -m reuse.future 8
.venv/bin/python -B -m reuse.results > reuse/results.txt
.venv/bin/python -B -m reuse.crossing
.venv/bin/python -B -m reuse.figure
.venv/bin/python -B -m reuse.verify --record
uv run --offline --with playwright --with pymupdf python -B reuse/render.py
```

The last command uses cached dependencies, Pandoc and local offline Chrome. The narrative is authored and must be checked against any new run. Raw artifacts are local. Fit times sum to 8.56 and 5.52 seconds for LR-08 and LR-09 respectively including relation preparation and checkpoint writes, excluding scoring, subsequent probes, verification and reporting. These are implementation measurements. Hashes and timings need not reproduce across machines.

The primary summary uses seed 8371 and 10,000 paired draws per comparison. The figure script additionally prints unadjusted exploratory 95% intervals. No selection on them. The logical penalties use the restricted training label map. They are distinct from explanations of the evolving classifier used in the split diagnostic. In the timing arms the implementation refreshes layer selection on each paired update. The full-run LR-08 regularizers refresh every ten updates. Expansion compares a single added unit only. Transfer tasks are shared across parents. All development networks are presented and the independent stage was ineligible.
