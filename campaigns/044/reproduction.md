# Decision 044 · Reproducibility and integrity record

[Consolidated scientific report](report.md) · [Authorization and caps](authorization.md) · [Experiment register](../../proposals/044/experiments.csv) · [Hypotheses](../../proposals/044/hypotheses.csv)

## Scope and sequence

The campaign lives on local branch `exploratory/044`. Baseline `06705f7433d8d9da9b0718f1657f2812174704f1` is unchanged. The proposal snapshot at a5d731f preserves the original design status. Owner approval superseded that status only for Waves I–IV. No E31–40 execution, access to protected splits, data uploads, neural repair, human recruitment, paid inference or cloud work.

|Revision|Record|
|---|---|
|f3e67e8|Adopted the proposed numeric caps, plus self-imposed storage and transfer bounds.|
|df3ab87|Locked sampling, outcomes, methods and gating in [protocol](protocol.md) after schema inspection and before scoring.|
|98601a5|Screen and [Wave I gate](gates.md) before receipt census.|
|0f94bfd|Shared receipt table and independent construction code.|
|58fa4c6|[Batch 2 rules](receipt-extension.md) while the census was running, before extension calls.|
|b4b34db|Finite ranking, subset checks and extension harness.|
|9ca78cf|Completed census and Wave II gate before Wave IV diagnostics.|

No frozen confirmation protocol was created. The extensions, tie-averaged ordering comparison, sample overlap check and mechanism interpretations are exploratory. The formal runner measures subset time, so regenerating its output changes that field. The analysis can verify all its decisions without changing it.

## Input provenance

Only the following public training objects were acquired. [Environment and file hashes](evidence/environment.json) record all five local Parquet files, the compiled Swift executable and local Tesseract language weights. [Acquisition source](fetch.py) pins revisions and shard paths and checks the Hugging Face LFS SHA-256 digests. The local Parquet total is 738,449,462 bytes. Metadata requests and unsuccessful index lookups are additional small transfers. Data and intermediate artifacts occupied about 719 MiB and 512 MiB on disk respectively, below the storage bound. Transfer was capped by file, with no automatic retries.

- [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), NAVER CLOVA, [project and annotation description](https://github.com/clovaai/cord), card marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Revision `7f0115a4b758a71d6473b8d085751692da2fef98`, data/train-00000-of-00004 only. All 200 row metadata splits checked as train. RGB conversion, white padding, synthetic distractors and lossy probes are local derivatives. The other shards remain unrequested. This preserves potential sources but does not certify an independent final holdout.
- [Speech Commands v0.02](https://arxiv.org/abs/1804.03209), Pete Warden, Google and contributors, [Pollen Robotics mirror](https://huggingface.co/datasets/pollen-robotics/speech-commands-v0.02), card marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Revision `278418261b4161f6603e06431fa05f9416aaee99`, data/train shards 0, 10, 20 and 30 of 43. The mirror's train labels and path were relied on. No cross-split identities were checked against inaccessible files. No personal profiles or new voice samples were collected. Selection used pseudonymous speaker identifiers in memory. The archive records row offsets and digests rather than identifiers, audio, images or OCR text. Digests may be linkable to original data and are for local use only.

The original audio endpoint exposed a script rather than separate train Parquet objects. Two conversion lookups returned 404. An alternate metadata lookup returned 401. No login was attempted. We used an anonymous train-only mirror. The CORD tree listing included split names and hashes, never protected examples. No assessment of rights for publication or third-party reuse is implied.

## Evidence and checks

- [Audio row selection](evidence/speech_inputs.json) and [call ledger](evidence/speech.jsonl). Reference and probe clips share no selected speaker, PCM digest or near-identical spectral fingerprint under the recorded Hamming threshold. Four ordered shards contain 7,893 rows total. Selected labels occupy 1,974, 610, 1,973 and 1,905 rows respectively. The sample stops at 21 eligible clips per word.
- [Receipt groups and exclusion reasons](evidence/receipts.json) and [clean calls](evidence/screen.jsonl). Proxy groups join exact sequences of annotated key categories and normalized key words or adjacent-pixel difference hashes within Hamming distance 10 over 256 bits. Connected components are formed before retaining representatives. No claim that merchant or layout identities are exact.
- [Model decisions](evidence/tables.jsonl), [finite witnesses and search orders](evidence/formal.json), [curves](evidence/curves.json), [per-prefix costs](evidence/prefix-costs.csv) and [post-screen diagnostics](evidence/diagnostics.json). Prefix wall seconds sum recorded shared calls. Replay seconds charge every observed wrong mask in the prefix. These simulated policies reuse the census and initiate no extra requests. Costs across prefixes must not be added.
- [Extension ledger](evidence/extension.jsonl), [arithmetic flags](evidence/arithmetic.json), [deduplication](evidence/coverage.json), [summary](evidence/summary.json) and [reconciliation](evidence/checks.json). Every ledger records the reservation before the outcome. All 1,683 keys paired successfully. The extension process had already finished when the session resumed. It was not retried.
- The Swift compiler warned that usesCPUOnly is deprecated. The engine used the local Vision framework, with language correction disabled. The OS framework is not a portable pinned neural checkpoint. Both fixed pipelines and speech algorithms lack comparable margin or gradient access. No confidence calibration, multiple trained seeds, physical test or human efficiency result was inferred.
- No container image is supplied because the Vision framework requires the macOS host. The environment manifest, pinned Parquet dependency and locked project environment support local replay. There is no independent cross-platform replication. A plot replay exposed a stale tick variable after a typing cleanup. The plotting reference was corrected and replayed without changing scoring rules. The protocol's cap of 96 receipt groups yielded 93 eligible groups. E25 reused the same 31 clean-correct pairs because a disjoint cohort was unavailable inside the chosen shard.

## Replay without new model calls

Run from the repository root with assertions enabled. The local dependency cache included PyArrow 26.0.0. The checks below operate on committed records and do not contact providers or call OCR. The record checks expect the saved evidence to remain present.

```sh
rtk proxy shasum -a 256 -c campaigns/044/SHA256SUMS
rtk proxy uv run --offline --with pyarrow==26.0.0 python -m pytest -q campaigns/044/test_campaign.py
rtk proxy uv run --offline --with pyarrow==26.0.0 python campaigns/044/ledger.py
rtk proxy uv run --offline --with pyarrow==26.0.0 python campaigns/044/diagnostics.py
rtk proxy uv run --offline --with pyarrow==26.0.0 python campaigns/044/plot.py
```

On the original host, the following additionally need the local CORD training object and original RGBs. They regenerate derived summaries without fresh inference.

```sh
rtk proxy uv run --offline --with pyarrow==26.0.0 python campaigns/044/analysis044.py
rtk proxy uv run --offline --with pyarrow==26.0.0 python campaigns/044/coverage.py
rtk proxy shasum -a 256 -c campaigns/044/SHA256SUMS
```

For provenance, the original local sequence used `fetch.py cord 0 10 20 30`, Swift compilation of `scan.swift` with `swiftc -O` into `artifacts/044/vision`, then `core.py`, `audio.py`, gate review, `tables.py`, `formal.py`, gate review and `extension.py`. Tesseract 5.5.2 used English LSTM with page segmentation 6 and one OpenMP thread. Do not invoke collection to check the evidence. Existing keys are memoized, and the original ledgers and local source files should remain immutable. Any independent future run would require separate scope, a clean directory, fresh accounting and the same gates.
