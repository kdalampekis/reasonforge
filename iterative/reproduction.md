# LR-03 · Execution and evidence ledger

Local CPU, Python 3.12.12, Torch 2.15.0, NumPy 2.5.5, deterministic algorithms, float64, one thread. No network, paid provider, accelerator, public release or sealed evaluation. The five-cycle study began from d7f2604. Training freeze 3ee3d20, scoring freeze 06cc88b, results 8078f45. Its failed screen stands. The expanded owner request arrived after the trajectory was known. The LR-02 training audit used 48 archived parents, with no training on previous evaluation data. New comparisons locked in 8704ef8, measurements in 0037b44. Supplement planned after inspecting development, committed with panel results at 201395a. It is post hoc.

## Read-only verification

Run at repository root using the existing environment. Raw models and histories remain local in ignored artifacts directories, separately hashed. Without them the CSV tests still exercise the reported outcomes.

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/ruff check iterative
.venv/bin/mypy iterative
.venv/bin/python -B -m pytest -q learning transfer iterative
shasum -a 256 -c iterative/raw.sha256 iterative/extension.sha256 > /tmp/lr03-hashes.log
```

The 2,497 pilot files and 2,249 extension files matched both manifests. Running python -B -m iterative.reproduce also repeats seed 6117, task 0, ReLU in temporary storage. All 37 state dictionaries, losses, decisions, reason families and batches matched. Repeated property students matched every parameter on all 32 parents.

## Fresh reproduction only

In a disposable checkout keep the original CSVs and manifests elsewhere before regenerating outputs. Supply the historical artifacts/transfer/p1 for the loss audit. Output creation is exclusive. Use the exports above. The original interrupted archive is only required to match its raw hash manifest. Clocks, serialization and original interruption artifacts need not be identical to reproduce estimates.

```sh
.venv/bin/python -B -m iterative.train
.venv/bin/python -B -m iterative.audit
.venv/bin/python -B -m iterative.summary
.venv/bin/python -B -m iterative.display
.venv/bin/python -B -m iterative.equivalence
.venv/bin/python -B -m iterative.extension dev
.venv/bin/python -B -m iterative.measure dev
.venv/bin/python -B -m iterative.extension new
.venv/bin/python -B -m iterative.measure new
.venv/bin/python -B -m iterative.student dev
.venv/bin/python -B -m iterative.student new
.venv/bin/python -B -m iterative.diagnosis
.venv/bin/python -B -m iterative.reliability
uv run --offline --with playwright --with pymupdf python -B iterative/render.py
```

The rendering step uses installed Chrome and Pandoc. The source report links to supporting files. The two PDFs are standalone reading copies.

## Costs and interpretation

- Recorded training driver CPU seconds were 44.974 pilot, 25.657 expanded development, 19.463 new panel and 5.843 / 6.015 supplemental students. These exclude separate analysis, rendering, interrupted attempt and pilot replay. No claim of matched wall time. Expansion CPU fields are cumulative within a multi-round arm. Pilot timing fields are per round.
- Each pilot arm runs six 1,024-row monitored scans, five leading to training. Each scan includes a NumPy cross-check. The audit repeats both forwards on training and withheld rows. Query ratios count logical training-domain rows once, exclude audit, cross-checks and final scan. Full-domain forward per update evaluates 1,024 rows even for sparse losses. Later steps reuse labels from 64 observed anchors. A nominal 64-slot batch is distinct within round. Replays, fillers and repeated rows differ across arms.
- Pilot mean CPU ms per trajectory for reason extraction / selection / training were 36.07 / 2.30 / 49.70 in reason and 38.38 / 0.51 / 50.84 in fresh. Extraction here is common monitoring. Timings on this hardware are descriptive.
- cells.csv stores scores after r rounds. Its selection fields concern the next round, hence zero slots at r=5. Parent is duplicated across inherited arms. In expansion cells, errors denotes current errors in the last selected batch before fitting. For students this describes initialization on anchors. Imported pilot rounds use zero placeholders in extension errors, active and cpu. Consult pilot cells instead. In geometry files gradients are pre-update vectors before operator projection. The odd and even columns of new contrasts denote majority and parity. The new family has one empty legitimate-support case retained with zero auxiliary term. Radius sentinels are 9 for no unrestricted reversal and 5 for no nuisance reversal.
- The student supplement initially stopped writing the first history because the support and uniform index keys collided with loss keys. Seven checkpoints were preserved at artifacts/lr03_interrupted. Renamed only the two index fields, reran the locked supplement and verified all seven sets of tensors against the rerun. No interrupted result contributes an extra unit. No outcome-based replacement. The original parent families and previously archived LR-02 material were untouched.
