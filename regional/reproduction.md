# LR-04 · Local evidence ledger

Based on e4bfdee. Reconstructed 448 LR-03 histories before any new fit. Design and implementation frozen at a1c219b. Two archive collisions stopped the initial job at seed 9101 after parent fitting and before repair. Both the contrast and complete order names were also used for masks. Commits 8f78625 and 35a6ae9 give masks distinct names. Preserved both interrupted parents. Every parameter matches the final parent. No method or cutoff changed. Scoring code locked at 253c9c6. The two count-matched comparisons were added after seeing results and frozen in 520034a. Their estimates cannot be treated as preregistered evidence.

Local CPU, Python 3.12.12, Torch 2.15.0 deterministic float64 and NumPy 2.5.5. No API, cloud, official test, sealed-data, publication or agent actions. Synthetic development and parallel replication only. Raw weights remain local.

## Verification in the research workspace

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/ruff check regional
.venv/bin/mypy regional
.venv/bin/python -B -m pytest -q regional iterative transfer learning
.venv/bin/python -B -m regional.verify
```

The verifier compares independent NumPy and Torch-table decisions for all 1,570 main checkpoint evaluations on both cubes. It checks all 110 matched checkpoints on training assignments and hashes 1,733 files. It also reruns all six acquisition plans and five budgets on seeds 9101 and 9106 with unavailable training targets set to 99 instead of −1, checking complete loss histories and final parameter equality. The policy only receives indices, predictions, masks and the seed. This is process-local access separation. Auditing and full-evidence comparisons can read truth. It does not simulate a hardened oracle service.

## Rebuild outcomes separately

Use an isolated copy without the shipped CSV output files, with the archived LR-03 histories at artifacts/lr03. Do not overwrite original results. Use the environment above. Run in order from repository root.

```sh
.venv/bin/python -B -m regional.history
.venv/bin/python -B -m regional.train
.venv/bin/python -B -m regional.audit
.venv/bin/python -B -m regional.summarize
.venv/bin/python -B -m regional.matched
.venv/bin/python -B -m regional.display
uv run --offline --with playwright --with pymupdf python -B regional/render.py
```

The last command uses local Chrome and Pandoc. Historical hash verification requires the original failed attempts, serialized files and logs. A fresh replay should compare numeric decisions and estimates. The archived seed-9101 interrupted folders are needed only for the original verification. Tests on shipped CSV data can run separately.

## Accounting and file map

- Ten parents. Per parent 11 inherited trajectories × 10 rounds, 30 limited-label fits from the parent, 16 single-round secondary fits and one parent. The matched supplement adds one ten-round trajectory and one short fit per parent. Rounds and budget prefixes are repeated measurements. They are not additional independent networks.
- The main fit driver took 16.618 CPU seconds, excluding interruptions, post-fit audit, replay, matched supplement and typesetting. Every optimizer step uses a full 512-row training forward. Ten rounds give 61,440 such row evaluations per trajectory. Each round also evaluates 512 rows before and after the update, plus 512 per optional acceptance trial. Replay compares two implementations. All 30-step branches use 15,360 optimization rows. Additional verification and acquisition costs differ. No equal wall-time claim.
- cells.csv records counts and measured costs. For limited policies r means labels. For secondary methods r is 1. Metrics lost, fixed and offTarget are relative to parent on training assignments. First, again and atRisk refer to held-out transitions. Training and evaluation have different roles. The single-round transition placeholders are zeros. The queried field for parent is a full-evidence audit convention, not a training charge. Rows and coverage refer to the explicit correction array and exclude anchor or auxiliary terms. Per-round CPU excludes shared preprocessing and post-fit evaluation.
- census.csv uses zero-based indices into terms and complete_masks in each domain.npz. owners maps terms to anchors. Reconstruct Good, Bad and Unknown with decompose using the corresponding order prefix. audit.npz stores every training and held-out logit table. log.json stores active rows, proposed losses and accepted fractions. Risk scores are conditional on declared model distributions. Means are per parent, counts of term instances overlap.
- gates.csv contains task-wise checks. Success requires both tasks. Marginal intervals in paired.csv and matched_pairs.csv use resampling within task. Prospective thresholds were unchanged. The first 80% crossing uses the task mean, not the average of per-parent crossing times.
