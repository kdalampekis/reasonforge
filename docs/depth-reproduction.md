# Reproducing the follow-ups within Z1–Z4

Use Python 3.12 and the locked environment at the new revision with the preserved inputs from 192870a. Start with the [previous reproduction guide](iteration-reproduction.md). Keep all historical roots. This batch requires the original X1 parents and input tables, v6 deep parents and vision checkpoints, the X6 coordinator inputs and the existing local Ollama model. The only new data access is to the existing Oxford training-pool trimaps inside the verified archive, for evaluation only. No new dataset downloads.

Decisions [034](decisions/034-adaptation.md), [035](decisions/035-blind-panel.md) and [036](decisions/036-minimality.md) define the primary follow-ups. Decisions [037](decisions/037-conditional-census.md) and [038](decisions/038-support.md) document the retrospective census and stronger coverage condition. Preserve the old results before regenerating. Run in a separate copy with empty v7 roots for independent collection. Assertions must be enabled. Completed records are reused, and incomplete episodes require inspection before a fresh run. The scripts used deterministic CPU training. Timing, databases and provider responses need not be byte-identical on rerun.

```sh
rtk proxy mkdir -p results/depth
rtk proxy uv run --offline python scripts/adaptation.py
rtk proxy uv run --offline python scripts/blind_panel.py
rtk proxy uv run --offline python scripts/minimality.py
rtk proxy uv run --offline python scripts/depth_boolean.py
rtk proxy uv run --offline python scripts/support_audit.py
rtk proxy uv run --offline python scripts/depth_checks.py
rtk proxy uv run --offline python scripts/depth_summary.py
rtk proxy uv run --offline python scripts/depth_plot.py
rtk proxy uv run --offline ruff check src scripts tests
rtk proxy uv run --offline ruff format --check src scripts tests
rtk proxy uv run --offline mypy src scripts --explicit-package-bases
rtk proxy uv run --offline pytest -q
```

Only adaptation.py uses the local language model. Replay starts at depth_boolean.py. Check preserved hashes before regenerating any derived files.

```sh
rtk proxy python3 - <<'PY'
from pathlib import Path
import hashlib,json
for run in ('regions','discovery','integration','iteration','depth'):
    files=json.loads(Path(f'results/{run}/hashes.json').read_text())
    for path,expected in files.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,path
    print(run,len(files))
PY
```

## Strong-model proposal · both stages disabled

The proposed direct endpoint is `POST https://api.openai.com/v1/chat/completions`. Public catalog checks on 12 December 2026 show function calling and structured output support for [GPT-4.1](https://developers.openai.com/api/docs/models/gpt-4.1) and [GPT-5.5](https://developers.openai.com/api/docs/models/gpt-5.5). The [deprecation schedule](https://developers.openai.com/api/docs/deprecations) gives 14 January 2027 as GPT-4.1's shutdown date. Recheck before approval. Do not silently replace an unavailable model.

|Exact snapshot|Standard uncached USD per million input / output tokens|Completion limit|Reserved dollars per request|
|---|---:|---:|---:|
|[gpt-4.1-2025-04-14](https://developers.openai.com/api/docs/models/gpt-4.1)|2 / 8|96|0.00896|
|[gpt-5.5-2026-04-23](https://developers.openai.com/api/docs/models/gpt-5.5)|5 / 30|1,024 including reasoning|0.05120|

The generalist baseline uses temperature zero. The reasoning snapshot uses low reasoning effort and omits temperature. Both return only schema-constrained actions and hypotheses. The larger output allowance covers internal reasoning and makes token costs unequal. Local Qwen2.5 3B, random legal and deterministic policies provide matched scientific comparisons. There are no hosted tools. Only the local coordinator executes actions, computes scientific results and accepts repairs.

The publicly listed models are unverified for this account. The [runner](../scripts/adaptive_pilot.py) requires separate owner approval of the models, endpoint and budget for each stage. It checks access via GET /v1/models/{snapshot} only after approval. The existing credential variable name is insufficient to establish provider identity. The proposed runner uses only an explicitly supplied OpenAI credential in process environment, never reads environment files, and never forwards another provider's credential. No authenticated lookup or paid call has occurred.

|Stage|Design per model|Total requests|GPT-4.1 maximum|GPT-5.5 maximum|Combined reservation|Stage ceiling|
|---|---|---:|---:|---:|---:|---:|
|Smoke|Seeds 11 and 23, generalist, roles, roles with memory at 000|108|$0.48384|$2.76480|$3.24864|$5|
|Comparison|Five seeds, three architectures at 000 and generalist at 100 and 010|450|$2.016|$11.520|$13.536|$15|

Each stage is a fresh comparison and pays for its own repeated cells. Review smoke failures, usage, adaptation benefit and provider compatibility before any separate comparison approval. No additional $10 stage has been scheduled. The [configuration](../configs/adaptive_pilot.json) currently authorizes $0. The older disabled proposal is superseded for this study.

Each episode allows nine completions, 16 selected validation attempts, up to 32 core tool calls, three fits of 60 updates each, 120 s for the coordinator, 25 s request timeouts and a 195 s elapsed limit checked at boundaries. Nominal per-episode maximums are 36,864 input tokens and either 864 or 9,216 completion tokens. The smoke maximum is 442,368 input and 60,480 completion tokens combined. At the local baseline's average usage, 108 calls would use roughly 29,700 input and 2,855 visible output tokens before provider differences and internal reasoning. There is no measured paid-token estimate.

Usage reservations charge 4,096 input tokens and maximum completion per attempt, with no cache discounts. The client checks prompt and payload bytes before sending, verifies reported usage after generation, enforces a locked per-model reservation ledger, rejects model drift, and leaves failed reservations pending. Halt on unavailability, malformed responses, missing usage, timeout, overspend, policy mismatch or failed tool checks. No automatic retry. Byte checks do not bound all provider tokenization or framing. Confirm pricing, no extra fees and provider-side spending controls before authorizing. The caps assume standard short-context billing with no regional uplift. The adapter was tested using in-memory responses only.

