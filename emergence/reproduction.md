# LR-07 · Evidence and replay

Protocol c3bc19a, implementation 092c21d. Synthetic CPU only, same local environment as synthesis/reproduction.md. The numeric gate and binary architecture operationalize the requested reliability and reachability requirements. No changes after seeing outcomes. The initial constant-output test caught a dtype issue with an empty clause family before fitting. A post-run summary accessed the NumPy record array size attribute instead of its size field. Corrected field lookup without rerunning training or modifying data.

From repository root with local artifacts and assertions enabled

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/ruff check emergence
.venv/bin/mypy emergence
.venv/bin/python -B -m pytest -q emergence synthesis internal regional iterative transfer learning
.venv/bin/python -B -m emergence.verify
.venv/bin/python -B -m emergence.details
```

Verification reloads all 576 checkpoints and checks all downstream tables, 74,112 anchored reason records via a separate subset scan, patch outcomes, inverse witnesses, progression arithmetic and 676 file digests. It shares model and design definitions. The manifest covers the 96 audit JSONs, checkpoints and four CSVs. Raw checkpoints and JSONs remain local under artifacts/lr07. Git preserves CSVs, hashes and code. State codes use low bit first with one representing +1 and zero representing −1. In metrics.csv bit5 indicates presence in any term. Only on the input layer does it identify the nuisance. Missing overlap is undefined. In patches.csv witness −1 means unreachable. same checks the same five semantic bits. All candidate outcomes are computed by exact lookup of neural downstream responses.

To regenerate use an isolated source copy with the artifacts parent directory present, no lr07 subdirectory and no generated emergence CSVs or manifest. Run the exports above, then

```sh
.venv/bin/python -B -m emergence.study
.venv/bin/python -B -m emergence.analysis > emergence/summary.txt
.venv/bin/python -B -m emergence.details
.venv/bin/python -B -m emergence.verify --record
uv run --offline --with playwright --with pymupdf python -B emergence/render.py
```

The original study process reported 8.59 s through the final parent audit, excluding CSV export and follow-up verification. Timings are local. PDF rendering uses cached dependencies, Pandoc and local Chrome with the browser offline. The report is authored text. Check numeric results before reusing on another platform. Resampling uses seed 72107. The replication is a second fixed set of fits under shared generators. No external validity or blind human review claimed.
