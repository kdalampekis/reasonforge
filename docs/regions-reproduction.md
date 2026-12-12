# Reproducing the region experiments

Use a fresh, offline checkout, the locked Python 3.12 environment, and the frozen local data and parents from [the previous procedure](next-reproduction.md). The main repository omits large data and artifacts. Recreate earlier campaigns at their recorded commits before adding new sources. Training IDX files must already be cached. Inputs include pilot_v1, strategies_v1, geometry_v2, images_v1, patch_v2 and results/next. No official test files are needed. Do not use Python optimization flags that disable assertions.

Run from the repository root. Commands use CPU and deterministic Torch settings. The local RGB probe reports absent manifests and skips unavailable tasks. Omit that command for exact reproduction of the reported non-RGB studies if new RGB data have since arrived.

```sh
uv run --offline python scripts/hull.py
uv run --offline python scripts/check_hulls.py
uv run --offline python scripts/region_boolean.py
uv run --offline python scripts/pair_ablation.py
uv run --offline python scripts/region_images.py
uv run --offline python scripts/recheck_regions.py
uv run --offline python scripts/region_images.py --controls
uv run --offline python scripts/transfer.py
uv run --offline python scripts/local_rgb.py
uv run --offline python scripts/benchmark.py
uv run --offline python scripts/region_tables.py
uv run --offline python scripts/region_view.py
uv run --offline ruff check src scripts tests
uv run --offline ruff format --check src scripts tests
uv run --offline mypy src scripts --explicit-package-bases
uv run --offline pytest -q
```

Each root below is under artifacts. Use new empty roots when reproducing. Some runners skip completed entries, some rewrite outputs, and benchmark history affects decisions. The original histories, checkpoints, and completed JSON records belong together. Run the checker and table scripts on copies to preserve originals. Runtime, serialization hashes, solver support choices and environment IDs can vary. Source evolved after the original run to add control flags, lint fixes, and independent audits. Compare decision arrays and certificate replay first.

|Root|Evidence|
|---|---|
|boolean_v3|Quantized decisions, state dictionaries, loss histories, gradient sign summary, complete changes and reason mask pairs, all pair interventions|
|regions_v3|Matched CNN checkpoints, development decisions, code visits, parent audit hash, held-input region masks and integer rechecks|
|eight_v3|Additional eight-source controls added after inspection|
|transfer_v3|Three shape conditions and synthetic admissions with exact decisions, repair witnesses, grouped metrics and training IDs|
|benchmark_v3|AG9 replay models and AG10 event logs, verified summaries, SQLite and checkpoints separated by policy|

[Hashes](../results/regions/hashes.json) bind recorded JSON, events, checkpoints and arrays. The replay script checks checkpoints, re-evaluates all main development decisions and compares benchmark summaries to the coordinator ledger. The independent hull checker rebuilds feature coordinates from rounded tensors and rational barycenters. No LP or SMT answer is required to replay a stored proof. D0 reason masks and category conventions are in [the previous guide](next-reproduction.md). The widened model has widths 18 and 10. Benchmark JSON stores the precise action menus, observations, elapsed seconds and scores. Providers run locally in trusted Python. Only parsed choices should cross a future provider boundary.

## Local RGB contract

For each of pets, cifar10 and waterbirds use data/DATASET/train.json with dataset, split equal to train, origin, license and sha256 of train.npz. The archive contains uint8 RGB images named rgb of shape N×32×32×3, integer label, stable source IDs and group. For Waterbirds group encodes binary background. Other tasks may use a dummy vector. Preprocessing and provenance must be documented by the data supplier. The adapter checks hashes, shapes, available group combinations and identical images with conflicting IDs. It cannot independently authenticate a supplier's split or license. It hashes source IDs into train, repair and development partitions within the training file and never feeds group labels to the model. It supports a small baseline only. Official evaluations, natural-background attribution and external data acquisition are outside this run.
