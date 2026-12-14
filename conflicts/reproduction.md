# LR-16 evidence and replay · 14 December 2026

c40bc91 is the unchanged LR-15 record. 44d86c5 locked the question, prior audit and study. 04d66f9 recorded E01 and froze the routing details. a45d42d locked the learner before scoring. Local offline CPU environment as in openworld/reproduction.md. No outreach or paid services.

From repository root with local evidence

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/ruff check conflicts
.venv/bin/mypy conflicts
.venv/bin/python -B -m pytest -q conflicts openworld acquisition mechanisms reuse emergence synthesis internal regional iterative transfer learning
.venv/bin/python -B -m conflicts.verify
```

The manifest covers 1,708 files including LR-15 NPZ inputs, LR-16 CSVs, the collective proof archive and local artifacts/lr16. LR-15 CSV sources remain under their original manifest. The verifier checks witness necessity, all alternative hypothesis indices and all 240 new checkpoints. The full E01 command repeats MARCO and Z3. Keep assertions enabled. The archive key is seed/policy. Bit i in mus, minimum or mcs denotes observation i in u with its parallel label, indexed from zero. Alternatives are zero-based row indices into openworld.world.H. A mask of zero in mcs is the empty correction. Each neural triple is mask, fixed value and class on the six-bit input. refuted contains terms contradicted on disclosed data.

For a rebuild use an isolated copy retaining LR-15 files, without generated conflicts CSVs, proofs.json, manifest.sha256 or artifacts/lr16. Run the exports above and

```sh
.venv/bin/python -B -m conflicts.prior > conflicts/prior.txt
.venv/bin/python -B -m conflicts.exact
.venv/bin/python -B -m conflicts.route
.venv/bin/python -B -m conflicts.diagnostic
.venv/bin/python -B -m conflicts.analysis > conflicts/results.txt
.venv/bin/python -B -m conflicts.plot
.venv/bin/python -B -m conflicts.verify --record
uv run --offline --with playwright --with pymupdf python -B conflicts/render.py
```

Rendering uses cached packages, Chrome offline and Pandoc. Check authored numerical text on rerun. The self-contained selector.html was checked on all eight selections. CPU timings, serialization hashes and solver-internal choices may vary. E01 extraction and checking summed to 12.17 s. The four-extension score computation for all policies together took 27 ms on the archived hybrid histories and 15 and 18 ms on clean and noisy tasks. These times exclude shared proof construction, teacher fitting and validation. Student optimizer time summed to 1.98 s. The score implementation inspects all 921 grammar rows counting overlaps, even when only the top extension is validated. Total selected-family rows including unrejected clean cases were 5,873 for all MUS and 8,035 for distance. A prefix of five denotes no fit among four options.

The post-hoc noSensor and sharedSensor conditions in sensitivity.csv are symbolic only. sharedSensor unlocks the bit on a visible collision and denies it otherwise. The altered-label cases and clean cases share splits and starting seeds. The LR-15 smoothing mixture and cluster bootstrap are retrospective. All new results are internal research outputs.
