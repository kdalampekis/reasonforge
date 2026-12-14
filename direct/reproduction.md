# LR-17 offline evidence

Use the repository root, existing local environment, Python assertions enabled, NumPy 2.5.5 and PyTorch 2.15.0 on arm64 CPU. Retain artifacts/lr17 alongside the repository for raw checks. This ignored directory contains 24 seed directories and toy, about 21 MiB. Git holds tables, code, report and hashes. The E1 sensitivity check reads controller/matched.csv.

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B -m direct.score
.venv/bin/python -B -m direct.verify
.venv/bin/python -B -m pytest -q direct controller conflicts openworld acquisition mechanisms reuse emergence synthesis internal regional iterative transfer learning
```

The score command without arguments checks hashes. Verify checks hashes first, enumerates every cube and its immediate generalizations independently of the fast prime extractor, prints sign-flip counts and regenerates curve.png. The archived scoring pass reloaded the trained weights and checked saved predictions, transcript membership, candidate ranking and final fixture errors. It did not independently reproduce the optimizer trajectories.

For a fresh rebuild in a separate copy without artifacts/lr17, direct CSV files or direct/manifest.sha256, run the following once using the same environment. No historical raw inputs are required for training.

```sh
.venv/bin/python -B -m direct.train
.venv/bin/python -B -m direct.score --record
.venv/bin/python -B -m direct.verify
uv run --offline --with playwright --with pymupdf python -B direct/render.py
```

The renderer uses cached dependencies, Pandoc and local Chrome. Compare predictions, terms and table values excluding seconds. Byte hashes identify this particular run. Times, serialization and PDF metadata can differ.

## Files

- setup.npz stores pool, initial observations, independent positive regions, nuisance masks and warm prime terms. The deterministic panel generator supplies the evaluation reference. Start and parent are the random and warm weights.
- Each regime-arm-block has a checkpoint and an array archive. Fields u, pred, after and novel are cumulative label indices, hard outputs, post-update primes and newly validated pre-update terms relative to the previous block. A term is (fixed-bit mask, required bits, class). Candidate rows contain base score, formal score, projection count, corrections, regressions, preservation, refutations, constructions and new C dependencies. Five-way order follows MENU in engine.py. Only selected weights are saved. Scores for rejected candidates remain available.
- states.csv records each accepted update block. Switch compares the two rankings on the same branch. Project counts projections in the accepted path. Novel counts eligible terms even on arms that ignore them. Training time includes a shared explanation audit, candidate computation and acquisition, excluding serialization. Summary rows aggregate over 24 tasks. Triggered counts eligible blocks. Mean labels and updates condition on reaching the threshold. Coverage and nuisance dependence use the full domain, while error and transitions use reserved points.
- contrasts.csv reports fractions, treatment minus control, paired within task. Multiply by 100 for percentage points. Only the first three fixed comparisons define the screen. Sign-flip and stratum diagnostics were supplementary. toy.csv stores step zero through 32 for each objective. None of those rows is a generalization sample.
