# Mechanism study · reproduction and decision record

Follow the [earlier local setup](depth-reproduction.md) at e16ad45, then apply the current revision. The locked Python environment, prior acquire_v4, value_v6, minimal_v7 and adapt_v7 artifacts and results/depth are needed. No local model server, network, vision dataset access or provider credentials are required for these runs. The new training uses deterministic single-threaded CPU operations. Use a separate copy with fresh mechanism_v8 and severity_v8 roots for a new run. Existing done.json records are reused. Keep assertions enabled.

[039](decisions/039-mechanism.md) fixes the primary contrasts before fresh collection. [040](decisions/040-obstructions.md) defines the historical obstruction audit. [041](decisions/041-severity.md) defines the post-inspection singleton study. Timings and serialized state may differ on another machine. Recheck hashes against existing files before regenerating results.

```sh
rtk proxy uv run --offline python scripts/mechanism.py
rtk proxy uv run --offline python scripts/obstructions.py
rtk proxy uv run --offline python scripts/mechanism_audit.py
rtk proxy uv run --offline python scripts/severity.py
rtk proxy uv run --offline python scripts/feedback_audit.py
rtk proxy uv run --offline python scripts/mechanism_report.py
rtk proxy uv run --offline ruff check src scripts tests
rtk proxy uv run --offline ruff format --check src scripts tests
rtk proxy uv run --offline mypy src scripts --explicit-package-bases
rtk proxy uv run --offline pytest -q
```

The paired audit loads all saved main branches and recomputes integer logits using PyTorch rather than the training pipeline's NumPy evaluator. Quantization uses the existing 256 scale. It rechecks proper subsets, source identity, equal mask costs in bits, distance matrices, validation results, data partitioning and common example hashes. The singleton script checks PyTorch and NumPy predictions after every fit. The obstruction script compares exact count transforms over all masks and checks the constructive witnesses. The historical acquisition replay uses previously trained parents and locally computed candidate orders.

```sh
rtk proxy python3 - <<'PY'
from pathlib import Path
import json,hashlib
for study in ('regions','discovery','integration','iteration','depth','mechanism','mechanism/severity','mechanism/protocol'):
    root,_,key=study.partition('/')
    file=Path('results')/root/((key+'_' if key else '')+'hashes.json')
    checks=json.loads(file.read_text())
    for p,h in checks.items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    print(study,len(checks))
PY
```

## Frontier comparison decision · no authorization

Both stages stay disabled. The previous [endpoint, public model pages, token limits and price assumptions](depth-reproduction.md) are retained as a dated proposal. The legacy configuration is also disabled. No commercial endpoint was contacted. No additional LLM experiment is proposed until the following design has a meaningful test.

**Hypothesis.** After a tool strategy has yielded at least one independently validated failure in its first eight trials, a stronger reasoning policy can earn more second-round valid failures than repeating its own initial action on the same eight new sources. The primary outcome is paired second-round hits minus hits for deterministic repetition. A switch has value only through actual semantic validation. Score failure to obtain first-round success separately, report total unconditioned yield and do not assign zero denominators a success rate. Compare policies on shared eligible episodes as a sensitivity analysis. Report the first strategy's gap to filtered opposing margin, which attains the feasible ceiling in this task.

**Current evidence against spending.** The historical specialist policy could have earned 25/25 reachable second-round hits by repeating. The local generalist had no room to improve on the six episodes in which it achieved first-round success. The memory policy also had no improvement opportunity in its five successful first rounds. All three either repeated or abandoned an already optimal rule. The current cases can detect harmful abandonment but cannot reliably distinguish productive adaptation from simply following a successful initial policy. A policy that starts poorly also has more potential improvement. A positive claim requires episodes with demonstrable headroom and an advantage in absolute yield against the strong deterministic baseline. This is a reason to defer the campaign.

**Frozen comparator.** The [13 protocol hashes](../results/mechanism/protocol_hashes.json) identify the exact previous prompts, action schema, acquisition code, input ordering, scoring, role definitions, coordinator, transport and budgets. [Raw replay](../results/mechanism/feedback.csv) includes the repeat score and filtered reference gap on all 130 previously observed local episodes. Do not train a selector on these scores and reuse them as an independent test. The local model chooses actions after feedback without updating its weights.

The disabled smoke design uses seeds 11 and 23 in cell 000 with single, specialist and memory arms. The separate comparison uses 11, 23, 37, 53 and 71 in 000 with the same arms plus generalists in 100 and 010. The nine decisions, 16 validation slots, three 60-step fits, 32 core calls, 195-second allowance and $5 and $15 ceilings are unchanged. Scoring uses checked tool outputs. No sealed rows or official evaluation files enter the campaign. These cells are development tasks with only five distinct seed blocks. Smoke execution could establish compatibility, never a confirmatory scientific comparison.

Before any approval, revalidate current provider availability, deprecation dates, endpoint compatibility, pricing and account limits. The direct provider proposal has no verified account access. Do not run the authenticated preflight, load credentials, or launch either stage without separate explicit owner authorization.

