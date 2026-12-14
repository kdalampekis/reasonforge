# LR-06 · Local reproduction

Historical baseline d67b6aa. Commit fed2577 froze the A implementation, operational benefit threshold and later gates. Commit fda4157 recorded A and fixed the feedback policies before B. A gate, B gate and the report use the original tables. The deadline illustration, trace comparison and term multiplicity are descriptive checks after B. No alternate gate or substitution.

Local macOS arm64, Python 3.12.12, NumPy 2.5.5, Torch 2.15.0, SciPy 1.18.1, C++17 via clang++ -O3, CPU. From the repository root with the archived local artifacts available, run

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/ruff check synthesis
.venv/bin/mypy synthesis
.venv/bin/python -B -m pytest -q synthesis internal regional iterative transfer learning
.venv/bin/python -B -m synthesis.verify
```

Keep assertions enabled. Verification checks SHA-256 on 168 files, including selected LR-05 parent inputs, LR-06 local evidence and seven CSVs. It checks all breakpoint masks, the numerical candidate outcomes from stored features, and each intermediate lazy optimum by enumeration. It recomputes minimal sets by Boolean closure, necessity and incompatibility by set operations, and regenerates the feedback counts and timing screen. It reuses the signed table and the LR-05 census. It is a separate calculation from branch and bound, with shared inputs. Git preserves the derived frontiers and trace export checked against those files. Unit tests also compare exact search with small brute-force problems. The shared object is a local build product excluded from the manifest.

**Isolated rebuild only.** Use a separate fresh source copy without generated synthesis CSVs, manifest.sha256, certificates.json or artifacts/lr06. Supply the archived LR-05 parent.pt, log.json, domain.npz and frontier.npz per seed under artifacts/lr05. A source checkout alone lacks those inputs. See internal/reproduction.md for historical provenance. From the root after the environment exports run

```sh
.venv/bin/python -B -m synthesis.baseline
.venv/bin/python -B -m synthesis.guided
.venv/bin/python -B -m synthesis.verify --record
.venv/bin/python -B -m synthesis.verify
.venv/bin/python -B -m synthesis.plot
uv run --offline --with playwright --with pymupdf python -B synthesis/render.py
```

The final command uses cached packages, local Chrome and Pandoc. Rendering typesets the archived narrative. Recheck numerical text before using it with any different measurements. Do not compare time-limited incumbents, elapsed times or serialized checkpoint hashes across machines as deterministic outputs. The numerical solver emitted a diagnostic preserved in phaseA.log. All 32 calls returned statuses. Cumulative memory is the process high-water mark. No sealed data, external services or publication.
