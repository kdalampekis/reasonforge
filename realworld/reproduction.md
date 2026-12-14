# LR-18 local replay

Run from the repository root using the existing environment on macOS arm64 with PyTorch 2.15.0, MPS, NumPy 2.5.5, Pillow, Matplotlib and Python assertions. The local data and artifacts trees are ignored by Git. The run needs approximately 1.5 GiB of derived data plus the original archives. Source maps, fitted models, candidate traces and feature tables live in artifacts/lr18. No credentials or hosted services.

## Verify existing record

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m realworld.seal
.venv/bin/python -B -m realworld.replay
.venv/bin/python -B -m pytest -q realworld
shasum -a 256 -c realworld/archive.sha256
```

Seal verifies the historical lock, including frozen code, archive digests, feature tables and all 171 checkpoint or weight files. Replay independently rebuilds the certificate images, predicts again and checks all supports. It does not refit or alter data. Test archive checks the active and fixed menu choices. The hash inventory supplements the original lock with local final arrays, original outputs and descriptive supplements. A Git-only copy cannot run raw verification.

## Regeneration in an isolated copy

Retain original training resources and archives identified by split_manifest.json. Use the two Fashion t10k files from the Zalando fashion-mnist data/fashion distribution. Their MD5s are checked in seal.py. Supply the official PyTorch resnet18-f37072fd.pth as artifacts/lr18/resnet.pth with SHA-256 checked by vision.py. Start without generated LR-18 files except these inputs, scripts, source documents and protocol. Do not run training commands over the archived record.

```sh
.venv/bin/python -B -m realworld.data
.venv/bin/python -B -m realworld.vision
.venv/bin/python -B -m realworld.base
.venv/bin/python -B -m realworld.train
.venv/bin/python -B -m realworld.seal --seal
.venv/bin/python -B -m realworld.seal --final
.venv/bin/python -B -m realworld.evaluate
.venv/bin/python -B -m realworld.replay
.venv/bin/python -B -m realworld.figures
.venv/bin/python -B -m realworld.supplement
uv run --offline --with playwright --with pymupdf python -B realworld/render.py
```

Training and final scoring were separated by the committed seal. A rebuild is a reproduction using already evaluated data. It cannot confer a second independent test. The renderer uses local Chrome and Pandoc. MPS kernels, clocks and model serialization can differ across machines. Exact raw hashes identify the original record. No cross-platform bitwise agreement is assumed.

## Reading the record

- Branch bundles key on A or B and policy. Each stores round 0–5 head tensors, acquisition indices, proposal scores, selected actions and block seconds. The parent is repeated across methods in learning_curves.csv. Count it once per seed.
- runs.csv includes endpoint outcomes, labels charged and steps proposed. Group baselines use training annotations on the parent set. The session incurs all 320 labels initially. Others draw 64 per round, with continued training ignoring those labels. Precomputed masks and variant rendering are common costs. Acquisition did not buy more than 320 new class labels.
- means.csv aggregates 12 seeds per cell. Statistics are fractions. Waterbirds g0–g3 are indexed by twice class plus background. Worst is computed before averaging seeds. Every official row was retained. Clean removes flagged exact duplicates. All clean counts equaled the official counts.
- Formal certificates include full hard outputs for each listed domain. The label refers to the original. See verification_scope.md for the diagnostic erasure exception. Diagnostics and unseen data are descriptive. Unseen images are deterministic from the source index.
- See methods.md for schedule, interventions, probability models and comparison logic. The relation to prior work is summarized in report.md and expanded in ../direct/report.md. The research history and source links are in ../docs/progress.md.

## Timing record

The sum of development trunk and feature-stage wall times was 119.5 s, including both compact fits. Final feature stages totaled 37.4 s. Baseline heads took 7.97 s in recorded fitting sections. The 3,156 adaptation paths accumulated 32.78 s inside timed blocks, including ranking, weight construction and training. Lookup compilation, preprocessing, plotting and file I/O are outside the block timers. A separate timed verification of the lock, regenerated panels, forward passes and all 55,296 certificates took 24.06 s wall time. Enumeration required no SAT calls. These components do not constitute a complete end-to-end latency benchmark.
