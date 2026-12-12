# Integrated experiments · reproduction

Use the Python 3.12 locked environment, enabled assertions and a separate working copy with the historical inputs in [discovery reproduction](discovery-reproduction.md). The starting revision was 5101da9. Keep the older artifacts and results in place, including acquire_v4, strategies_v1, probability_v1, transfer_v3 and results/next/balanced.json. The [protocols](decisions/023-integration.md) and decisions 024–027 specify the original and post-inspection comparisons. Use fresh v5 output directories when rerunning. Completed records are reused. A skipped run is not independent replication.

## Local training archives

The owner approved these three dataset downloads. The files already exist locally under `data/downloads/`. Each link below refers to the exact archive. The manifests contain MD5, SHA-256, origin and source notes. Do not redistribute images. Keep complete archives separate from training inputs. The original Stanford Waterbirds connection failed. We used the pinned [WILDS source](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/waterbirds_dataset.py) mirror.

|Archive|Bytes|Provenance|
|---|---:|---|
|[images.tar.gz](https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz)|791918971|[Oxford-IIIT Pet](../results/integration/pets.json)|
|[annotations.tar.gz](https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz)|19173078|Pet species from trainval.txt|
|[cifar-10-binary.tar.gz](https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz)|170052171|[Toronto binary](../results/integration/cifar10.json)|
|[waterbirds_v1.0.tar.gz](https://huggingface.co/datasets/pangwei/wilds-waterbirds/resolve/9df26fc8b17c3e54650b0ee634ab2d7804c638f1/waterbirds_v1.0.tar.gz)|489289072|[WILDS v1.0](../results/integration/waterbirds.json)|

Staging validates archives and copies named regular members under `data/<task>/raw/`. The initial run recorded SHA-256 and checked Oxford and Toronto MD5s and Waterbirds size. Subsequent staging also enforces these exact SHA-256 values. Raw provenance.json hashes each staged member. Only training images enter the adapter. Waterbirds metadata is used to select split 0 before image loading. No official test or validation images are extracted for evaluation. Official evaluation members remain inside the archives.

|Task|Raw paths|Train / repair / development|
|---|---|---:|
|pets|annotations/trainval.txt, images/<stem>.jpg for its 3,680 names|2194 / 717 / 769|
|cifar10|data_batch_1.bin through data_batch_5.bin, 50,000 records|30215 / 9825 / 9960|
|waterbirds|metadata.csv and original img_filename paths for 4,795 split-0 rows, all distinct place_filename values|2885 / 937 / 973|

The adapter corrects EXIF orientation, converts to RGB and resizes JPEGs bilinearly to 32×32. Binary CIFAR planes retain native resolution. It writes train.npz and train.json under each task directory. Exact pixel hashes group sources before any intervention. This does not deduplicate near-identical subjects. Waterbirds place is evaluation metadata except for the explicitly privileged balance arm.

## Bounded local pilot

[Settings](../configs/local_science.json) override the [base coordinator](../configs/scientist.json) for this run only. The local [adapter](../src/reasonforge/integration/local.py) requires an already installed Ollama model qwen2.5:3b (3.1B, Q4_K_M) matching digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b` on 127.0.0.1 port 11434. No pull or provider fallback. A replacement must implement the [completion interface](../src/reasonforge/discovery/scientist.py), enforce choice-constrained JSON, report usage and preserve the separation between action selection and tool results.

* Six policies × five seeds. Only single, team and memory request model output. Sequential role prompts use one model. Memory contains at most three earlier same-arm summaries. No final labels, direct file access or executable provider output. Temperature zero and per-episode seed. Invalid calls are recorded as failures without retry.
* Nine decisions per episode with 4,096-token context, conservative 3,072-byte prompt precheck, 3,072 reported input tokens checked after generation, 96 generated tokens and 25 s request timeout. The core coordinator allows 32 tool calls (18 used), three 60-step training jobs and 120 seconds. Three preliminary tasks precede it with up to 75 additional seconds of model time. The 16 candidate validations are batched inside acquisition. Provider requests and tool calls are separate counts.
* Original 135 requests consumed 35,568 reported input and 3,353 generated tokens, about 2,371 and 224 per model episode. The later menu diagnostic used 30 more requests and 5,790 / 726 tokens. Local API expenditure was $0. Electricity and hardware are excluded.
* A repeat of the original model arms caps nominal tokens at 414,720 input and 12,960 output. At illustrative rates of $10 and $40 per million respectively this gives $4.6656 before provider overhead. Including the optional menu audit would give $5.7024 under the same assumptions. These are hypothetical rates. Paid allowance stays **$0**. A remote campaign requires owner approval, actual pricing and preflight enforcement of billed tokens including overhead.

## Commands

Run from repository root. The scripts performing analysis write derived files under results/integration. Save the original manifest separately before regeneration. No model server is required to replay saved results. Rerunning model inference can differ across backends and versions. Timings, serialization and raw provider logs can change hashes.

```sh
rtk proxy uv run --offline python scripts/factorial.py
rtk proxy uv run --offline python scripts/environments.py
rtk proxy uv run --offline python scripts/classifier_study.py
rtk proxy uv run --offline python scripts/local_science.py
rtk proxy uv run --offline python scripts/menu_audit.py
rtk proxy uv run --offline python scripts/stage_rgb.py pets cifar10 waterbirds
rtk proxy uv run --offline python scripts/local_rgb.py
rtk proxy uv run --offline python scripts/debug_rgb.py
rtk proxy uv run --offline python scripts/balance_rgb.py
rtk proxy uv run --offline python scripts/audit_envelope.py
rtk proxy uv run --offline python scripts/integration_checks.py
rtk proxy uv run --offline python scripts/integration_replay.py
rtk proxy uv run --offline python scripts/integration_tables.py
rtk proxy uv run --offline python scripts/integration_plot.py
rtk proxy uv run --offline ruff check src scripts tests
rtk proxy uv run --offline ruff format --check src scripts tests
rtk proxy uv run --offline mypy src scripts --explicit-package-bases
rtk proxy uv run --offline pytest -q
```

For local verification before overwriting any output, run the following against the preserved evidence. The v5 manifest includes .pt, .npz, .json and .jsonl in the seven study roots. Database files, downloaded archives and historical parent directories are outside this manifest. RGB parents live in artifacts/rgb_v3 keyed by dataset, train archive hash and seed. The local model request and response files live in artifacts/local_v5 and artifacts/menu_v5. We commit compact results and hashes, keeping training data and large artifacts local.

```sh
rtk proxy python3 - <<'PY'
import hashlib, json, pathlib
for study in ("regions", "discovery", "integration"):
    hashes = json.loads(pathlib.Path(f"results/{study}/hashes.json").read_text())
    for path, expected in hashes.items():
        assert hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest() == expected, path
    print(study, len(hashes))
PY
```

