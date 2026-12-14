# Acquisition and synthesis ledger · 14 December 2026

85b2050 preserved LR-11. 49c6362 locked the provenance audit and studies, 7dcbe8a locked queries, 176d749 locked compilation and neural comparisons before scoring. Offline macOS arm64, local Python 3.12, Torch CPU, NumPy and Z3 5.5.0. No prior evaluation data, payments, remote publication or live annotators.

From repository root with the archived artifacts available

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/ruff check acquisition
.venv/bin/mypy acquisition
.venv/bin/python -B -m pytest -q acquisition mechanisms reuse emergence synthesis internal regional iterative transfer learning
.venv/bin/python -B -m acquisition.verify
```

The 1,092 hashes cover twelve CSVs plus local model and array files under artifacts/lr12 (including all original, final policy and synthesis neural checkpoints). The actual file list in manifest.sha256 is authoritative. Git carries hashes and tables. The verifier checks partitions, evidence, anchored terms, version counts, logged status transitions, prediction replay, hybrid and compiled outputs. It shares grammar and model definitions. Repeating the audit also requires rerunning Z3. No trust in generated text is required to assign proof states.

For a fresh replay in an isolated copy with artifacts parent present, no artifacts/lr12 and no generated acquisition CSVs or manifest, run the exports above followed by

```sh
.venv/bin/python -B -m acquisition.acquire
.venv/bin/python -B -m acquisition.synthesis
.venv/bin/python -B -m acquisition.audit
.venv/bin/python -B -m acquisition.summary > acquisition/results.txt
.venv/bin/python -B -m acquisition.verify --record
uv run --offline --with playwright --with pymupdf python -B acquisition/render.py
```

Replay compares decisions and objective values. Machine timings, SMT witness choices and binary serialization may differ. Rendering uses local Chrome, Pandoc and cached packages. Check the authored report before using it with reruns. teaching.html is self-contained. The three teacher options were checked offline in Chrome.

Inputs are integers with bit zero the first feature. A prime is (mask,value,claim), matching an input when its bitwise intersection with mask equals value. Uniform prior over distinct function tables. Acquisition scripts have access to the synthetic oracle for queried points only by code convention. This is an algorithmic separation, not cryptographic isolation. Once entropy vanishes, tied entropy-based scores use the first remaining pool point. The core.py version filter is shared. Timing in queries.csv covers policy-specific selection and update separately. Proof checking took 0.154 s in aggregate. Synthesis arm times summed to 4.13 s, excluding common teacher preparation. Hybrid reuses the warm checkpoint. Cached certificate labels are counted once. Pair and feature probes are separate uncached diagnostics. No cost estimate for a human expert.

For the primary paired bootstrap use seed 1214, 10,000 draws of 40 parent error differences. For the secondary refutation interval use seed 1215 with the same draws on paired defective-count differences at step eight. No simultaneous interval adjustment for descriptive results. The semantic penalty is applied only to explicitly certified regions for the rules source. In points it reduces to warm training. Explicit enumeration with sum-product weighting is feasible here. A PSDD implementation was not benchmarked.
