# LR-01 reproduction record

Use repository root with the pinned uv environment. The observed runtime was Python 3.12.12, NumPy 2.5.5, PyTorch 2.15.0, Apple arm64, deterministic CPU float64. LR-01 is independent of the historical Decision 046 approval. Prior files remain at 5751cf2. Literature and Boolean tests preceded registration at 24a56b9. Code freeze 6efce60 preceded fitting. Research outputs stay local.

## Inspect without fitting

```sh
rtk proxy .venv/bin/python -B -m pytest -q learning
rtk proxy .venv/bin/python -B learning/compare.py artifacts/learning/replay1
rtk proxy env OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -B learning/verify.py artifacts/learning/pilot1 learning/tables
```

The first checks include the old finite relation implementation. The second requires the local paper cache and historical files. It validates 48 historical files, 30 paper hashes and 1,696 pilot files. It compared all 1,696 with a clean, separate rerun. All files were byte-identical except fit.json where only loss histories were compared because of clocks. The final audit uses independent NumPy forwards with bit strings and explicit disjoint-set incidence enumeration for every prime term and clause. It checks decisions, slots, labels, all stored OOD accuracies and four paired block vectors. It does not prove external semantics, exact real arithmetic or statistical independence.

## Recompute in unused directories

```sh
rtk proxy env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -B learning/pilot.py artifacts/learning/new
rtk proxy .venv/bin/python -B learning/analysis.py artifacts/learning/new artifacts/learning/new-tables
rtk proxy .venv/bin/python -B learning/verify.py artifacts/learning/new artifacts/learning/new-tables
rtk proxy .venv/bin/python -B learning/compare.py artifacts/learning/new
```

PDF production uses pandoc and local Chrome via the offline Playwright environment in render.py. No published or human-reviewed result is implied.

## Evidence map

Each SEED-TASK folder contains the shared manifest train.npz with the tag permutation, observed x and y and 12 intervention matrices. Each slot stores candidate integer, independent label, anchor index, donor index, XOR mask, wrong prediction, outside complete reason, actual flip, exact minimal flip and desired flip. Even slots keep core, odd slots change it. menus.json lists donor and ordered masks. Within each source, edited features use bits 0–7. The fixed tag occupies bits 8–10. Binary positions count from zero at the least significant bit. A region preference mismatch means no preferred edit was present for that policy under the menu. For non-region policies the diagnostic preference_miss column describes the complete-region proxy, not an internal score.

Per arm, .pt is the state dictionary, .npy the 4 × 256 finite logit table by increasing train tag and low-byte assignment. JSON stores sufficient masks then necessary masks at each training anchor. A sufficient mask is interpreted as a conjunction of equalities to the anchor, a necessary mask as a disjunction. fit.json records every pre-step objective plus seconds for fitting, checkpoint and table construction with extraction, and selection. The parent selection time includes all policies. evaluation.npz contains held-out inputs, labels, shortcut outputs, weights and logits. metrics.json and [raw.csv](tables/raw.csv) cover all 512 model states. Columns are proportions except distinct counts, objective and seconds. [Primary](tables/primary.csv) and [all contrasts](tables/comparisons.csv) use percentage points. Confidence is joint wrong and >90% maximum softmax probability. Invariant SR means at least one nuisance-free term on a training anchor. It need not be semantically valid. No masked semantic label is inferred from a prediction.

## Cost and failures

Primary run 12.335 process CPU seconds, peak reported RSS 303,742,976 bytes, 18,616,119 bytes in pilot1. Summed per-model clocks give 6.418 seconds fitting, 3.628 checkpoint / forward / extraction, 0.422 combined proposal generation. No isolated extraction speed claim. Rerun 13.252 CPU seconds and 303,677,440 bytes peak RSS. No new evidence units from replay. Each pass used 32 parent starts and 480 restarts from frozen weights, 27,840 optimizer updates, 32,768 anchor extractions and 49,152 generated training slots. For each pass, trained-state prediction checks cover 524,288 train-domain rows plus 262,144 evaluation rows each in Torch and NumPy. Gradient, optimization and verification scripts have additional forward work. No GPU, API or existing sealed evaluation. No contribution hypothesis had a confirmatory sample size.

Before execution one non-binary expectation failed and was corrected from the original figure. Static checks also caught an initialization issue before fitting. No fit, split, replay or test endpoint was dropped. A public repository readme initially returned 404 for uppercase spelling, and two publisher downloads needed a retry or alternate primary link. Public PDFs are cached privately, excluded from the Git results. Their text was screened with targeted full-text checks. Exhaustive manual coverage of all papers, proofs, software and citing literature is not established.
