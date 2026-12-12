# Z studies and stronger-model pilot

Use the locked environment and the preserved parents at 0a7bb1c. [Y-series reproduction](integration-reproduction.md) includes the exact public archives, training-only adapter and Ollama digest. Preserve the data files and all existing artifacts. Use a separate copy with empty v6 roots for fresh collection. Run sequentially in this order. The original run overlapped independent jobs, so times include resource contention. All image training uses deterministic PyTorch CPU kernels. Keep assertions enabled. Protocols [028](decisions/028-blind-vision.md), [029](decisions/029-value.md), [030](decisions/030-vision-arms.md), [031](decisions/031-stress.md), [032](decisions/032-proxy.md) and [033](decisions/033-conditional.md) distinguish initial comparisons from post-inspection work.

```sh
rtk proxy uv run --offline python scripts/vision_train.py
rtk proxy uv run --offline python scripts/vision_probe.py waterbirds pets cifar10
rtk proxy uv run --offline python scripts/context_shift.py
rtk proxy uv run --offline python scripts/value_study.py
rtk proxy uv run --offline python scripts/stress.py
rtk proxy uv run --offline python scripts/iteration_audit.py tools waterbirds pets cifar10 finish
rtk proxy uv run --offline python scripts/conditional_audit.py
rtk proxy uv run --offline python scripts/iteration_plot.py
rtk proxy uv run --offline ruff check src scripts tests
rtk proxy uv run --offline ruff format --check src scripts tests
rtk proxy uv run --offline mypy src scripts --explicit-package-bases
rtk proxy uv run --offline pytest -q
```

Only stress.py needs the installed local model server. Completed records are reused. A partial episode directory must be preserved and investigated before repeating an interrupted run. No automatic retry. The audit and plot scripts regenerate derived files. Compare manifests first. Serialization, raw model calls, clocks and database bytes can vary across runs.

```sh
rtk proxy python3 - <<'PY'
import hashlib, json, pathlib
for run in ("regions", "discovery", "integration", "iteration"):
    files = json.loads(pathlib.Path(f"results/{run}/hashes.json").read_text())
    for name, h in files.items():
        assert hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest() == h, name
    print(run, len(files))
PY
```

## Proposed paid comparison · locked off

The [configuration](../configs/strong_pilot.json) carries a proposed generalist model identifier, **gpt-4.1**, with no approved endpoint, model or dollars. This is a comparison proposal. We have not established model availability, pricing or API compatibility for the owner's account. The supplied credential variable name does not identify an approved host. The local baseline is Qwen2.5 3B Q4_K_M. Use one stronger snapshot in three arms to separate role and memory effects. Compare against the 25 episodes each for local generalist, random legal actions and deterministic heuristic. No pilot output is a sealed evaluation.

The [runner](../scripts/strong_pilot.py) passes a transport to the same [benchmark](../scripts/stress.py). The [remote adapter](../src/reasonforge/integration/provider.py) targets HTTPS chat completions with constrained JSON, token accounting and no redirects or retries. [Local transport](../src/reasonforge/integration/local.py) and remote transport implement the same completion interface. A proposal supplies one allowed action and a short hypothesis. The coordinator controls the domain, hypotheses tested, verifier, probability engine, interventions, training, validation and ranking. Models cannot supply numerical evidence or proof states. Specialized agents are sequential role prompts with one shared model. Memory exposes only the previous three same-arm, same-condition summaries. Task descriptions and observations are shared except for this treatment.

Each arm gets five presentation conditions × five paired seeds with nine decisions each, or 225 requests. An episode includes 16 acquisition validations, one support diagnosis, three further diagnostics and three 60-step training jobs. The two acquisition decisions and support decision precede the coordinator. Its limit is 32 tool calls with 18 observed. The core limit is 120 s plus three 25 s preliminary request allowances. The remote runner checks a 195 s elapsed limit per episode. These checks operate at call boundaries. Blocking I/O timeouts are 25 s. They do not provide hard OS process preemption. The three paid arms together allow up to 675 requests and 225 trained branches.

|Scope|Maximum input / output tokens|Maximum planning cost|
|---|---:|---:|
|Request|4,096 / 96|$0.0448|
|Episode|36,864 / 864|$0.4032|
|One condition per arm|184,320 / 4,320|$2.016|
|One complete arm|921,600 / 21,600|$10.08|
|All three arms|2,764,800 / 64,800|$30.24|

The local run measured 57,916 input and 5,818 output tokens for one full arm. An initial planning estimate is about 174,000 input and 17,500 output tokens across three paid arms, approximately $2.44 at assumed ceilings of $10 and $40 per million. Memory, tokenizers and chat framing can increase usage. These are illustrative assumptions, not a tariff or a spending authorization.

Require explicit owner selection of a model, approval of the endpoint and spending ceiling before enabling any paid arm. Verify bounded input framing, structured output support, rates including overhead, a provider-side hard cap and absence of separate unmetered charges. The local byte checks and post-response usage checks cannot guarantee external billing. Lower approved budgets stop at the next unaffordable reservation. One shared locked ledger reserves the maximum cost before each attempt. Pending requests halt the campaign across restarts. Stop on a timeout, malformed action, absent or excessive usage, unexpected termination, failed tool validation or loss of integrity. Preserve the failed reservation for review. No autonomous retries, fallbacks or endpoint discovery.

Only an approved run may request the credential from process environment at send time. No automatic environment-file reading. Keep the credential scoped to the approved host. Do not put credentials in configuration, logs, command arguments or the repository. The ledger records request digests, host, model, actions and counts. Local provider tests use a fictitious in-memory transport. No live remote validation has occurred.

