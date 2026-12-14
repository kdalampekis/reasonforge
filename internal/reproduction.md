# LR-05 · Evidence ledger

Local CPU. macOS arm64, Python 3.12.12, Torch 2.15.0, NumPy 2.5.5. Synthetic runs use deterministic float64. Image runs use separate float32 processes. No external data acquisition, official tests, paid campaigns or remote push. Historical state 3378702 remains available.

## Freeze and ordering

- 8262fee froze the formal design and synthetic implementation. 7062c0c locked the CNN protocol and preserved synthetic design statistics. e24da5e froze synthetic scoring and resampling before withheld scoring.
- 9b07fc7 archived primary outcomes and specified the separate masked-label and five-step compression checks. Joint-versus-singleton intersections in witnesses.csv are descriptive checks performed after seeing frontiers. No selection rule or weights were changed.
- The first archive test parsed a floating count as an integer and failed on the string 0.0. Corrected the parser only. All 30 joint tests passed subsequently. No parent failed the minimum witness count. All main outcomes, unfavorable estimates, zero-witness image cells and nonpassing screens are retained.

## Local verification

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/ruff check internal
.venv/bin/mypy internal
.venv/bin/python -B -m pytest -q internal regional iterative transfer learning
.venv/bin/python -B -m internal.verify
PYTHONPATH=src:.:scripts .venv/bin/python -B -m internal.vision_replay
```

The manifest covers 1,129 local evidence files in artifacts/lr05, lr05_vision and lr05_supplement. Git contains the source, raw hashes, summary and seed CSVs. A clean source-only checkout lacks the archived CNNs, datasets and tensors. The isolated replay of 10101 reproduced all 28 state dictionaries including initialization, selected counts, frontier, numerical arrays and loss sequences. CNN replay checked 38,880 end-to-end decisions including repeated natural and code-zero cases. These are not independent sources.

## Rebuilding in an isolated copy

Keep original outputs separate. Use a copy without generated internal CSVs or lr05 artifact folders. Training and CSV writers use exclusive creation. Preserve historical training data and the images_v1 and vision_v6 checkpoints. Run the exports above before these commands.

```sh
.venv/bin/python -B -m internal.train
PYTHONPATH=src:.:scripts .venv/bin/python -B -m internal.vision
.venv/bin/python -B -m internal.audit
.venv/bin/python -B -m internal.stats
.venv/bin/python -B -m internal.supplement
.venv/bin/python -B -m internal.witnesses
.venv/bin/python -B -m internal.display
uv run --offline --with playwright --with pymupdf python -B internal/render.py
```

The PDF build uses local Chrome and Pandoc. Compare numeric arrays and recorded estimates. Clocks and serialized files need not reproduce byte hashes on a new run. The original manifest is for the archived files only.

## Evidence schema and cost

For a seed directory, domain.npz stores anchors, labels, memberships, candidate gradients and owner indices. diagnosis.npz stores row blocks in term, complete, contrast order. groups columns are local incorrect count, correct count, gradient norms and cosine. gradients retain the two vectors for every group. neurons order is 32,16,1. fix and damage give one entry per neuron and region. A zero-support correction gradient is stored as zero. Missing local preservation uses the protected union. NaN cosine denotes undefined direction.

frontier.npz indexes both count arrays by mask. Each bit set deletes that hidden unit's output coefficient. frontiers.csv reports each nondominated count pair once. The representative column for the exhaustive set names the first mask for the pair. Deployed cap checkpoints additionally minimize cut count among equal optima, so their masks may differ. Observed includes the parent, tested trained models and selected cap masks. It is not exhaustive. Static masks have no training path. Zero path, time and norm placeholders there do not measure optimization. terms.bin stores 33 little-endian uint16 offsets and uint8 literal masks. Quoted storage is membership payload, not a model-size comparison.

The primary synthetic training driver recorded 13.938 CPU seconds including about 0.54 seconds per parent for enumeration and 0.06 for the mechanism analysis. The image fit driver recorded 1.633 CPU seconds through training, before development scoring. Both omit separate post-fit verification, supplements and reporting. The discrete sweep tested 536,870,912 mask–assignment pairs, using cached hidden vectors. The independent matrix replay repeats those comparisons. A training arm uses 30 × 512 classifier rows and six training monitors plus the withheld pass. These are logical row counts, excluding second numerical implementations and reading tensors. Each task shares one selection census per parent. Compressed comparisons charge classifier rows separately from storage and count no SAT calls. For the five-step replay the reported 1,024 overhead rows include the initial full table and final 512-row training verification, excluding the additional common held-out audit.

Raw image metadata store source indices, parent hash, fixed code domains, memberships and outgoing weights. Waterbirds background metadata enter only scoring. RGB corner edits preserve the nominal source ID. They have no independent natural-image semantic certificate.
