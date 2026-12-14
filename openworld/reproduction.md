# LR-15 local replay · 14 December 2026

Preserved 4421188. Commit 3d311ba contains the prior audit and pre-run protocol. 4ab21b9 locks acquisition before observations. 9648537 locks the shared candidate union, ordering and integration before evaluation. No retuning or changes to historical results. Same CPU-only local environment as acquisition/reproduction.md.

From repository root, with local artifacts

```sh
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/ruff check openworld
.venv/bin/mypy openworld
.venv/bin/python -B -m pytest -q openworld acquisition mechanisms reuse emergence synthesis internal regional iterative transfer learning
.venv/bin/python -B -m openworld.verify
```

The 2,707 hashes cover 2,700 local files under artifacts/lr15 and seven CSVs. Git preserves source, tables and the manifest. The verifier reloads all 1,400 neural state dictionaries, checks partition isolation, verifies identical logits across the hidden dimension, independently reconstructs the first elimination index, repeats expansion and scores held-out predictions. It shares generation and expansion code. The retrospective analysis uses artifacts/lr12 and its separate manifest. The first sensitivity read used the LR-15 z key on an LR-12 archive. Correcting it to hist affected no training or selection.

Rebuild in an isolated copy with existing LR-12 evidence, no artifacts/lr15 directory, no generated openworld CSVs and no LR-15 manifest. After the exports run

```sh
.venv/bin/python -B -m openworld.prior > openworld/prior.txt
.venv/bin/python -B -m openworld.world
.venv/bin/python -B -m openworld.expand
.venv/bin/python -B -m openworld.analysis > openworld/summary.txt
.venv/bin/python -B -m openworld.sensitivity > openworld/sensitivity.txt
.venv/bin/python -B -m openworld.verify --record
uv run --offline --with playwright --with pymupdf python -B openworld/render.py
```

PDF typesetting uses local Chrome, Pandoc and cached packages. Authored text must be checked against any new run. Timing and checkpoint hashes can differ across hosts. Acquisition timing covers only policy scoring. Out-of-family totals ranged from about 0.05 to 0.18 s per policy for 800 decisions. Candidate preparation summed to 0.19 and 0.16 s on entropy and hybrid histories. Integration summed to 5.73 s excluding shared acquisition and preprocessing. No wall-clock speedup claim.

Seeds 15001–15100 and target generator 15000. Twenty parents per stratum with replacement of task identities. First=11 denotes no rejection after ten queries. step zero counts initial evidence. Query ranking never receives target formulas or hidden values. Input indices are available to the simulation, but rank features are invariant to flipping the hidden bit. A refresh of the complete acquisition record after contradictory visible rows simulates a sensor access. Hybrid revealed it ten times, entropy fifteen times, for 160 and 240 retrospective feature values respectively. Deployment would require continued sensor access. No cost equivalence with labels assumed.

The primary comparison uses 10,000 stratified parent resamples, seed 150. Distinct-target sensitivity averages repeated truth tables and resamples unique outside functions, seed 1510. Integration intervals are exploratory, seed 1501. LR-12 paired differences use seed 151. The prior archive comparison measures signed one-bit connected components and prime signatures as proxies only. No mechanism identity is inferred.

Protocol clarifications. XOR plus a third literal was sampled through random permutations like the other generated departures. The ambiguous phrase about additional XOR cases does not describe extra draws. All strata have exactly twenty. The disagreement heuristic after exhaustion uses the stated low-error set for committee draws, while closed entropy uses soft likelihood. Candidate counts simulate ordered checks after full vectorized scoring. Rejection unlocks expansion at the end of acquisition. No real-world benchmark or delivery to third parties.
