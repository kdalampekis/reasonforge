# LR-11 · Reproduction ledger

Baseline 7907746. aa644f3 froze the study. f19e42f fixed extraction, sampling, training and metrics. c5bd37f archived E02 and froze timing eligibility before new fits. Original LR-09 data are historical motivation only. No external inputs or paid services. Same local Python 3.12, float64 Torch CPU and NumPy environment as LR-07. Use the repository root.

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/ruff check mechanisms
.venv/bin/mypy mechanisms
.venv/bin/python -B -m pytest -q mechanisms reuse emergence synthesis internal regional iterative transfer learning
.venv/bin/python -B -m mechanisms.verify
```

The SHA-256 manifest covers 6,168 files. Raw artifacts stay local under artifacts/lr11. Git retains source and CSVs. A block uses seed 110000 + 100 times count + index from 0 to 9, plus 30000 for E03. task.npz stores the input mapping, labels, training order, supports, activation of each mechanism and both signs of truth primes. Per budget and arm the archive contains state dictionaries, loss and layer trajectories, both prediction tables and the final prime list with semantic violation flags. Each prime is a fixed-bit mask, fixed values and predicted class. The low eight bits are semantic, bit eight nuisance. The direct packed-bit verifier checks every partial assignment against the truth table independently of the training extractor, replays 3,040 checkpoints and recalculates strong-shift error. It shares the original input/forward definition. The tests also compare prime sets at anchors with the historical formal library.

In a separate clean copy without artifacts/lr11 or generated mechanisms CSVs, create the artifacts parent if absent. Use the same exports then run

```sh
.venv/bin/python -B -m mechanisms.experiment
.venv/bin/python -B -m mechanisms.analysis > mechanisms/summary.txt
```

The original gate qualified only inv and combined. The timing command below is specific to that outcome. It adds three matched arms at four schedules. Never overwrite the evidence archive.

```sh
.venv/bin/python -B -c 'from mechanisms.experiment import run; run(True)'
.venv/bin/python -B -m mechanisms.verify --record
.venv/bin/python -B -m mechanisms.summary > mechanisms/secondary.txt
.venv/bin/python -B -m mechanisms.nested
uv run --offline --with playwright --with pymupdf python -B mechanisms/render.py
```

The authored report uses cached dependencies, Pandoc and local offline Chrome. Check numerical text before using a new execution. The screen bootstrap uses seed 117, exploratory intervals seed 1171. The matched-test budget audit and secondary intervals are descriptive. A one-off console summary failed due to a missing import of COUNTS and was repeated using the explicit count list. No fits or thresholds changed.

Recorded fit and checkpoint times sum to 13.05 seconds for E02 and 12.16 for E03. Common relation preparation took 0.23 and 0.15 seconds respectively. Timing excludes generation, post-fit scoring, independent replay and report production. All arms shared relation setup, even when unused. Timings are local and hashes differ across re-executions. Use decisions, prime sets and objective values for comparisons.
