# Offline reproduction of discovery and probability studies

Use Python 3.12, the locked uv environment and the unchanged local parent campaigns described in [the prior guide](regions-reproduction.md). Start with an empty set of new output roots. Earlier campaign IDs may depend on historical source hashes. Recreate older inputs at their original revisions. Current dependencies include pilot_v1, strategies_v1, geometry_v2, images_v1, patch_v2, transfer_v3, the train-only IDX cache, results/next and results/regions. Preserve original checksums and versions. Run in a separate copy when comparing outputs. Assertions must be enabled.

```sh
uv run --offline python scripts/acquire.py
uv run --offline python scripts/acquire.py --filtered
uv run --offline python scripts/diagnose_layers.py
uv run --offline python scripts/expand_proofs.py
uv run --offline python scripts/finish_expansion.py
uv run --offline python scripts/coalitions.py
uv run --offline python scripts/image_diagnosis.py
uv run --offline python scripts/replay_native.py
uv run --offline python scripts/probability_study.py
uv run --offline python scripts/probability_controls.py
uv run --offline python scripts/scientist.py
uv run --offline python scripts/check_discovery.py
uv run --offline python scripts/discovery_tables.py
uv run --offline ruff check src scripts tests
uv run --offline ruff format --check src scripts tests
uv run --offline mypy src scripts --explicit-package-bases
uv run --offline pytest -q
```

The acquisition runner rebuilds the same parent for the filtered regime and checks all weights against the original. The additional blind random-flip comparator lives in filtered_v4, labeled blind_flip in the aggregate blind table. The two budget prefixes share query logs. Ranking seconds include generating all rankings. Counterexample attempts, accepted labels and model table probes are different costs. The original numeric results are in [runs](../results/discovery/runs.csv), [summary](../results/discovery/summary.csv), [proofs and interventions](../results/discovery/evidence.json) and [hashes](../results/discovery/hashes.json). Intervals are in native units. X1 uses random as reference, native images use scratch, layer comparisons use full, gates use random, gradient rows use failure, and first circuit records use the circuit baseline. PR5 controls use random. An absent first hit is censored at budget plus one.

|Local directory inside artifacts|Records|
|---|---|
|acquire_v4 and filtered_v4|Input permutations, source rows, label logs, proof supports, losses, checkpoints and exact decision arrays|
|diagnosis_v4|Layer coordinates by parent reference, requirements, separators, initial timeouts, cores, learned states|
|gates_v4|All coalition predictions and metrics, mixed differences, donor IDs, derivatives, trained states|
|native_v4|Forty states, complete translation grids and gradient audit|
|probability_v1 and prob_controls_v1|Priors, thresholds, ranks, witnesses, circuit and neural states, selected examples and curves|
|scientist_v4|Role-bound tool events in JSONL and SQLite, validated summaries and checkpoint hashes|

The branch finisher checks the two remaining free source IDs for seed 11. Different solver heuristics or platforms can produce different support sets. Stored [propagation](../results/discovery/expansion.json) and [branches](../results/discovery/branches.json) can be checked without regenerating them. The exact and timeout records are kept separately. A fresh image run now calculates gradient reductions in double precision. Earlier FP32 reductions remain in the original manifests. The replay computes translations by changing padding and compares every quantized class. No shared history from a prior policy should be used for a clean evaluation.

## Missing local RGB inputs

The repository requires offline runs. No network client is used by the importer. The local search found cached loader code without the required archives or pretrained RGB checkpoints. The optional command `uv run --offline python scripts/prepare_rgb.py` checks for the following contents under data/DATASET/raw. Follow it with `uv run --offline python scripts/local_rgb.py` when source permissions and data are available.

|Dataset|Original distribution and required relative paths|
|---|---|
|pets|[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) images.tar.gz and annotations.tar.gz. Use annotations/trainval.txt and only its listed images/STEM.jpg. Species 1 and 2 map to 0 and 1. The source page identifies CC BY-SA 4.0 and original image ownership. Retain attribution and license details.|
|cifar10|[Toronto CIFAR-10 binary edition](https://www.cs.toronto.edu/~kriz/cifar.html) cifar-10-binary.tar.gz, published MD5 c32a1d4ab5d03f1284b67883e8d87530. Place data_batch_1.bin through data_batch_5.bin directly in raw, each 10,000 records of 3,073 bytes. No test_batch.bin or Python pickle is read.|
|waterbirds|[Waterbirds distribution](https://nlp.stanford.edu/data/dro/waterbird_complete95_forest2water2.tar.gz) used by the [group robustness dataset setup](https://github.com/facebookresearch/BalancingGroups/blob/main/setup_datasets.py). Use metadata.csv with img_filename, split, y, place and each referenced split 0 image. Other split images are skipped. Check the original bird and scene image terms before use.|

Each raw folder also needs provenance.json with origin and license strings and a sha256 object mapping every consumed relative path to its checked digest. The importer validates file hashes, converts JPEG inputs to 32×32 RGB, preserves metadata, groups identical image content before splitting and refuses to replace an existing train archive. This is not license authentication. Source terms must be established by the data custodian. A synthetic Waterbirds fixture exercises the importer with absent validation and test images. These fixtures are excluded from research measurements.

## Campaign controls

[The frozen configuration](../configs/scientist.json) enables fixed, random and heuristic policies only. It carries instructions, seed order, the method menu, deadline and zero budget. A provider bridge accepts injected JSON transports and validates choices and length limits. There is no network implementation or credential reader. Even future live agents must receive only allowed summaries, run under enforced billing caps, and use the same tools and gates. Any real provider experiment needs separate explicit budget authorization.
