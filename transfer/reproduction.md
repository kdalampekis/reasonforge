# LR-02 reproduction record

Run from the repository root. All training and validation were local CPU work on macOS arm64 with Python 3.12.12, NumPy 2.5.5 and Torch 2.15.0. Use the existing offline environment. The local raw archive is separate from Git. The CSV evidence and statistical checks travel with the source. A source-only checkout cannot verify local file hashes or recover LR-01 parents.

## Order of commitment

- d5f5713 fixes LR-01. Its compare script passed 1,696 file checks, 48 decision pins and 30 reference checks.
- c83c893 records diagnosis and pilot design. 838a61b and eb4f896 lock computation and pilot analysis. Six blocks 5201–5206. The five-contrast selection is exploratory.
- 4fd992b and 3ed09ab lock the new comparison and implementation. Sixteen blocks 6101–6116. Pilot observations contribute no rows to its tests.
- Conditional breakdowns, additional support and geometry diagnostics are descriptive. No further tuning or replacement. No sealed evaluation or paid service.

## Read-only checks

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B learning/compare.py
.venv/bin/python -B -m pytest -q learning transfer
shasum -a 256 -c transfer/raw.sha256 > /tmp/lr02-hash-check.log
```

The last command checks the **original** 8,706 local files (146,827,541 bytes). Replay training can produce different clocks, serialized containers and metadata paths. Compare tensors, decisions and numeric effects separately. Archived tests reconstruct all four exact sign tests directly from paired accuracy counts.

## Rebuild in a separate disposable checkout

Make the LR-01 raw training archive available under artifacts/learning/pilot1. Use a fresh empty artifacts/transfer. In the reproduction copy keep the shipped transfer/pilot and transfer/independent directories elsewhere for comparison. Output directories are exclusive. Use the exports above.

```sh
.venv/bin/python -B -m transfer.diagnose artifacts/transfer/diagnosis
.venv/bin/python -B -m transfer.engine artifacts/transfer/p1
.venv/bin/python -B -m transfer.summary artifacts/transfer/p1 transfer/pilot
# Confirm selection.json agrees with the frozen independent comparison.
.venv/bin/python -B -m transfer.independent
.venv/bin/python -B -m transfer.testpanel
.venv/bin/python -B -m transfer.verify artifacts/transfer/p1 transfer/pilot 11
.venv/bin/python -B -m transfer.verify artifacts/transfer/ind1 transfer/independent 16
.venv/bin/python -B -m transfer.mechanism
.venv/bin/python -B -m transfer.display
uv run --offline --with playwright --with pymupdf python -B transfer/render.py
```

The last step requires local Pandoc and Chrome. Use execution logs for original timings. The two fit drivers recorded 58.945 and 50.047 CPU seconds, peak resident bytes 324,829,184 and 308,805,632. These exclude separate verification, recovery and reporting. Aggregate branch training clocks were 26.353 and 14.244 seconds, extraction 0.327 and 0.832, planning 9.877 and 20.093. The 1,024-row training forward is shared in size per update. Each model sees 512 or 1,024 withheld inputs at evaluation. Matching updates leaves unequal active support and planning costs.

## Evidence map and corrections

Under p1 and ind1 each seed-task-architecture directory stores inputs.npz with anchors, training cube, truths, logits and selections, evidence.json with exact families, checkpoints, loss histories, post-training families, changes.json, vectors.npz, eval.npz and scores.json. Read effects.csv at parent and arm level. In means.csv the pooled task and architecture are coded −1. In paired.csv slot differences for continuous plans measure weight differences. In proofs.csv oldErrorsFixed requires correcting all previously wrong members. fullRegionFixed also checks previously correct members. See constraints.csv for actual support and subgroups.csv for complete versus two by core.

Before fitting, the harness required a local import path for LR-01 and a tensor shape fix for expansion. On independent archive inspection the post-training shuffle.json was found to have overwritten the group metadata of the same name. The saved post-training evidence is intact. recover.py reconstructed groups from locked seeds into artifacts/transfer/restored and replayed 128 arms from saved parents. All 3,840 logged losses and all final tensors matched exactly. These replays add no independent observations. The sole persistence change in engine.py writes future group metadata as shuffle_bins.json. Verification and support analysis read either layout. No estimates, choices or cutoffs changed.
