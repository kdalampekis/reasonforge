# NeuroLab — Formal Explanation-Guided Neural Network Debugging
## Architecture, implementation specification, experimental roadmap and Claude Code handoff
**Version:** 1.0 | **Status:** proposed implementation baseline; no experiments claimed completed

## 0. Read this first (instructions for Claude Code)

Build a standalone, reproducible experimental laboratory for discovering and repairing defective classifier decision logic. The owner's central idea is to turn mathematically validated explanations into useful new supervision, then automate the work a human researcher would normally do with specialized tool-using agents. This is an exploratory engineering/research project, not a paper-first initiative. Preserve the breadth of the proposed experiments; do not silently reduce the project to gradient attribution, agent prompting, generic adversarial training or fairness only.

Start with the deterministic mathematical engine, implement and test its tools, execute the first local experiments, and report measured results. Build agent adapters around these same tools, not separate mock algorithms. Do not wait for an LLM API key to implement or execute offline work. Never fabricate experimental outcomes or claim a proof from an LLM. Do not launch paid API or cloud workloads without an explicit bounded budget from the owner. No publication, remote push or external data upload is assumed authorized. Keep this project independent from CertifiedPL and What Would Be Enough, while allowing future integrations.

This document consolidates the two supplied prior analyses and the owner's subsequent clarification; where older descriptions conflict, the mathematics-first clarification controls. All architectures and thresholds below are initial experimental defaults, not empirical findings or fixed research conclusions. Record justified changes in an ADR; preserve the original comparison and announce deviations.

### Definition of success

A demonstrator must take a trained classifier, discover (without access to the hidden planted shortcut annotation) a certified sufficient reason, establish a semantic failure using independently labeled or construction-certified counterexamples, perform at least two distinct actual training interventions, verify the status of the original reason on each repaired checkpoint, and report independent task accuracy and regression metrics. Eventually agents should autonomously operate the laboratory, select and compare interventions, and propose new experiments. A polished dashboard is desirable but cannot substitute for this demonstration.

## 1. Motivation and scientific questions

The inspiration is a UCLA formal XAI lecture example in which a classifier's prediction can be guaranteed by a surprisingly small number of pixels. A person cannot in general recognize a complex object from three arbitrary pixels, but a learned classifier can encode such a shortcut. The exact lecture illustration should be verified before claiming a literal cats/dogs reproduction; the project will reproduce the *phenomenon*, initially in a controlled digit or shape task. A correct prediction with a low classification loss can conceal a defective decision function.

The core questions:
1. Can we extract mathematically faithful sufficient/necessary reasons for correct and incorrect predictions?
2. Can we distinguish legitimate compact evidence from semantically insufficient or biased reasons?
3. Can a sufficient reason be converted into a family of targeted counterexamples without blind search?
4. Can we reuse these witnesses in training, constrained optimization, symbolic repair or representation learning?
5. Can we verify that the old reason is invalidated, required reasons hold, and new bad reasoning has not emerged?
6. Can we improve real generalization, not just a displayed heatmap or a single witness?
7. Does an adaptive tool-using agent team select better experiments/interventions than a fixed algorithm or single agent under matched budgets?
8. Can a scientific memory of successful and failed interventions improve subsequent choices?

Non-goals: prove biological or psychological causation from input-output explanations; claim that every short reason is bad; claim general fairness from direct feature independence; pretend exact reasoning is scalable to arbitrary CNNs/transformers; require agent agreement as evidence; optimize a frozen final test set.

## 2. Formal model and evidence semantics

Let f_theta: D -> C be the deterministic hard-label classifier obtained from the actual deployed preprocessing, logits, decision threshold/argmax and documented tie rule. D is explicitly represented (finite assignments, bounded real box, or constrained feasible domain). Let g: D_sem -> C denote task ground truth where it is known; D_sem may be a strict subset of D. A dataset label is evidence about g, not a complete specification of it.

For x in D with f(x)=c, and feature subset S, define r_S(z) := AND_{i in S}(z_i=x_i). General reasons may instead constrain values, sets or intervals; implement equality literals first.

S is sufficient iff D(z) AND r_S(z) AND f(z)!=c is UNSAT.
S is subset-minimal iff for every i in S, D(z) AND r_{S minus i}(z) AND f(z)!=c is SAT. A globally minimum-cardinality explanation additionally requires ruling out all smaller subsets (not just greedy deletion). Label these separately. Require D AND r_S SAT and x satisfies the reason. Empty reasons can legitimately occur for constant classifiers.
A contrastive explanation is a subset T of features whose allowed changes permit a different decision while all other features are fixed, and is minimal under inclusion. Under the usual fixed-feature semantics, minimal contrastive sets and minimal sufficient sets are hitting-set duals. Do not conflate a contrastive set with an arbitrary adversarial perturbation.

Complete reason: represent the disjunction of all instance-consistent sufficient prime implicants of the class formula, or compute with symbolic selection/quantification when applicable. For binary unconstrained inputs, class formulas are the Boolean functions f=1 and f=0; complete reason is instance-specific. General sufficient/necessary reasons over multivalued features, domain constraints and variable-minimality are an extension, not equivalent to independent one-hot literals. Maintain domains and feature group semantics explicitly.

### 2.1 Verification contracts

For each query construct a model/domain/preprocessing hash, solver encoding, query hash, version, timeout and result:
- PROVED: sound UNSAT of the violation query.
- REFUTED: SAT with witness replayed on the intended model and domain.
- UNKNOWN: timeout, unsupported operator, numerical ambiguity, incomplete search, abstraction not resolved.
- ERROR: tool failure or inconsistent artifact; never silently convert into a proof.

SAT/UNSAT refer to the encoded domain. A neural verifier using floating point or tolerances may establish a bound but must not automatically be advertised as an exact implementation-level certificate. Start exact with integers/rationals and explicit tie rules. For ReLU class margins, encode each competitor with the correct strict/non-strict inequality based on tie preference. Check the PyTorch forward and encoded function agree on exhaustive finite fixtures or targeted points; record precision assumptions. For truly exact proof claims, use exact rational/fixed-point deployed checkpoints and defined arithmetic; rationalizing float weights alone certifies a mathematical abstraction, not bit-exact float execution. Record solver proof objects when supported; otherwise call a sound UNSAT result solver-backed evidence, not a portable checked certificate.

### 2.2 Bias, dependencies, robustness

Partition x=(z,a) into permitted and protected coordinates. Verify direct decision independence by checking D(z,a) AND D(z,a') AND f(z,a)!=f(z,a'). A witness is a pair, not a single prediction. For a particular x, fix z and ask whether a feasible protected-only change flips the result. In the unconstrained full Cartesian domain, a decision is biased iff all its sufficient reasons include a protected feature; classifier bias iff some decision is biased (equivalently some prime implicant includes a protected feature). Do not transplant this equivalence uncritically to dependent features. Protected-attribute invariance does not eliminate proxies, disparate impact or causal unfairness. Measure group performance separately, and only use a causal fairness property if an explicit causal model is supplied.

Robustness: minimum Hamming changes to flip a discrete decision (or specified Lp perturbation budget for continuous inputs). Report local/global, exact/bounded/estimated separately. Necessary reasons help target the boundary; sufficient reasons help test overconfidence from a small subset.

### 2.3 Specification language

Support constraints with IDs, provenance, priority hard/soft, scope/domain and tolerance:
- REQUIRE_SUFFICIENT(r,c): forall z in D, r(z) -> f(z)=c.
- FORBID_SUFFICIENT(r,c): exists z in D with r(z) and f(z)!=c (requires feasible r).
- REQUIRE_MINIMAL(r,c): sufficient plus every one-literal removal refuted.
- INVARIANT(transform, domain): paired classes agree under a valid transformation.
- FORBID_FEATURE_DEPENDENCE(A,D): direct paired query.
- REQUIRED_ALLOWED_REASON(x, allowed_features): existence of at least one sufficient reason using only allowed features; does not forbid alternatives.
- EXACT_REASONS(x,R): complete enumeration/equivalence only on supported finite domains.
- PREFER_REASON / PRESERVE_PREDICTIONS / MIN_ACCURACY: optimization or evaluation criteria, not automatically logical facts.

Before repair, check hard constraints for consistency on the supported domain. Example conflicting required rules A&B->1 and A&C->0 overlap when A&B&C is feasible. Fixed-label witnesses may also contradict desired rules. Return conflict cores where possible; otherwise UNKNOWN. A fully specified complete set of prime implicants determines the associated class function; if the complete target function is known, direct synthesis or supervised oracle learning is a baseline, not a reason to claim retraining is essential. Partial specifications are the primary realistic use case.

## 3. Diagnosis: what is a defect?

A short reason is a candidate, not a defect. Record its size, minimality status, spatial dispersion, foreground overlap (if annotation legitimately available), coverage under a stated sampling distribution, agreement with semantic predicates, transferability to opposite classes and stability under transformations. Do not rank purely by length. Include legitimate one-feature tasks and compact class markers as negative controls for false positives.

A formal reason proves how the function behaves on an input region; does not prove the true class or causal mechanism. Require independent semantic evidence to confirm a task defect:
- synthetic generator with explicit oracle and label-independent nuisance variables;
- real image labels plus transformations certified by construction (e.g. edit a known reserved margin outside the object);
- real image annotations/human validation for uncertain edits; multimodal LLM assessments remain provisional unless independently validated.
If a reason is sufficient only inside a local ball or a feasible manifold, counterexamples must stay there. No semantic witness within budget means unresolved, not safe.

Classify findings as suspected, formally established behavior, semantic counterexample confirmed, repair attempted, reason refuted after repair, empirically improved, regressed, or unresolved. Multiple reasons may coexist; breaking one is not global alignment. Inconsistent model encoding or suspect truth labels are separate error types.

## 4. Counterexample engine

A. Preserve reason/change true class: choose opposite-class source z from discovery pool; set S to x_S using a label-preserving operation, then check domain and equality and independent label. If reason is proven sufficient, old f(z')=c is predicted by theorem and must replay. Store both original and modified image, source ID, mutation mask, oracle provenance and confidence. A sound reason cannot be contradicted on same old model/domain; a contradiction means a broken encoding or implementation.
B. Change reason/preserve class: randomize or replace suspicious features under independently justified label-preserving transformations. Test consistency and confidence before/after. The original reason by itself does not imply the model must change output when it is removed.
C. Constraint-directed search: on synthetic domains search D AND r AND g!=c with SAT/SMT or enumerator; optionally maximize distance/diversity, minimize edits and ensure balanced class/group coverage. For real data use exact constraints on known features, not an invented symbolic oracle for image semantics.
D. Contrastive-guided search: generate witnesses around necessary/contrastive sets, separating allowed perturbations from semantics-changing ones.
E. Generative extensions: segmentation-aware background edits, inpainting/diffusion, diverse latent candidates; recheck literal constraints after generation and independently validate semantic labels. Avoid training on low-quality generated artifacts; reserve diverse evaluation edits from separate sources and generator seeds.
F. Protected feature pairs: produce feasible paired examples, use known labels or invariance supervision only when permitted by task spec. Do not relabel solely from fairness assumption.
G. Fallback: approximate candidates from saliency/occlusion, random or gradient search; mark them empirical until verified.

Maintain disjoint source IDs before augmentation. All derived examples inherit source split and lineage. Deduplicate by exact hash and perceptual checks where feasible. Never transplant final-test inputs into training. Log unsuccessful attempts as well as successful examples.

## 5. Agent architecture: mathematics first

Agents are tool operators, not mathematical oracles. All extraction, verification, training, metric calculation and proof status transitions are implemented as independently callable deterministic/seeded services. The agents read artifacts, formulate hypotheses, choose parameters and select experiments. The same tools must run via CLI and fixed policies without LLMs.

Seven roles, initially implemented as typed role adapters on one orchestration process (not seven required expensive model calls per operation):
1. Principal investigator: chooses next experiment, budgets, objectives, competing hypotheses, stopping rules; never has final holdout labels.
2. XAI specialist: proposes instances and explanation queries, selects exact/approximate methods, compares alternative reasons and requests minimality checks.
3. Verification specialist: translates structured property templates into verifier calls, reviews statuses and replay artifacts; cannot override solver outcome or fabricate a proof.
4. Domain specialist: receives actual input/reasons/domain metadata; proposes semantic hypotheses and label-preserving transformations; cannot confer independent ground truth from its own opinion.
5. Counterexample scientist: orchestrates constraint and generation tools, filters and validates candidate witnesses, requests diversity, tracks provenance.
6. Neural network specialist: selects existing repair implementations; proposes parameter grids, layers, loss terms, training schedules or new algorithm specs. Actual PyTorch/solver code trains models. Novel code changes require separate tests and review before inclusion; no arbitrary shell execution from agent-generated strings.
7. Independent evaluator: receives immutable model candidates, frozen protocol and held-out evaluation service; judges computed outcomes, regressions and uncertainty. No write access to candidates or training labels from holdout. Reports aggregate development results to PI; final sealed evaluation is run separately.

Agents have typed tools and structured responses. Use Pydantic models and provider-agnostic interface, optionally Pydantic-AI later. Baseline DeterministicPolicy must execute same workflow. Single generalist agent and specialized team share tool capabilities, model budget and data access for fair comparisons. Agents may propose alternative hypotheses but cannot set protected status fields. Never feed hidden shortcut labels to discovery agents; use separate evaluator-only oracle metadata.

Tool registry:
| Tool | Inputs | Outputs |
|---|---|---|
| inspect_model | checkpoint_id | architecture, preprocessing, domain, metrics |
| predict | model_id, batch_ref | logits, hard labels, replay IDs |
| extract_reason | model_id, sample_id, mode, budget | reason artifact, queries, status |
| verify_property | model_id, property_id, budget | proof/refutation/unknown artifact |
| enumerate_reasons | sample_id, limit, timeout | set, completeness flag |
| diagnose_bias | model_id, domain, protected set | pair witnesses or proof |
| discover_counterexamples | reason_id, strategy, pool, budget | witness batch and lineage |
| validate_semantics | sample lineage, oracle_id | valid/invalid/unknown evidence |
| propose_training | typed intervention parameters | validated config, not code execution |
| train_candidate | parent_id, config_id, seed, budget | checkpoint, curves, run manifest |
| evaluate_candidate | checkpoint_id, protocol_id | metrics, intervals, regressions |
| compare_candidates | run IDs, selection policy | computed ranking/Pareto set |
| search_memory | task/defect filters | historical artifacts, not unrestricted test data |

All tool invocations validate IDs/schema/budget. Enforce allowlisted config options, experiment timeout, maximum rounds, max candidate jobs, max token/compute costs. Record prompt/model IDs, tool calls and results, seed, decision rationale, errors and cost. Agent output cannot modify ledger entries. Avoid putting secrets or raw sensitive inputs in model prompts.

## 6. Orchestration and scientific memory

```mermaid
flowchart TD
  A[Baseline checkpoint] --> B[Formal XAI tools]
  B --> C[Diagnosis agents]
  C --> D[Verifier and witness engine]
  D --> E{Defect confirmed?}
  E -->|No| F[Unresolved or reprioritize]
  E -->|Yes| G[Neural network specialist]
  G --> H[Competing training jobs]
  H --> I[Independent evaluation]
  I --> J{Accept candidate?}
  J -->|Yes| B
  J -->|No| G
  I --> K[Scientific ledger]
  K --> C
  K --> G
```

State machine: CREATED -> BASELINE_READY -> EXPLANATION_READY -> DIAGNOSED -> WITNESSES_READY -> REPAIR_QUEUED -> TRAINED -> EVALUATED -> ACCEPTED/REJECTED/UNRESOLVED. Separate child runs per intervention/seed, immutable parents and artifacts. Failures/UNKNOWN remain visible. Resume idempotently; atomic writes and locks for concurrent jobs. Default maximum 3 repair rounds, 4 candidate configurations per round, explicit per-query and total budgets. No infinite loop when no witness is found. Keep the original model and each candidate, choose via predeclared development criteria rather than declaring newest best.

Scientific memory: structured SQLite plus JSONL and artifacts sufficient for local MVP. Later PostgreSQL/MLflow if needed. Store task family, architecture, defect fingerprint (reason literals, semantics), interventions, hyperparameters, budget, evaluation metrics and uncertainty, negative findings, source hashes. Query by defect type and objective. Do not train the memory policy on held-out evaluation tasks. Outer loop: fixed heuristic vs history retrieval vs PI adaptive selection, later contextual bandits/RL with separate meta-train/test tasks and resource-aware reward. No automatic modification of fundamental verification rules.

## 7. Repository design and engineering standards

Use Python 3.11/3.12, src layout, typed interfaces, pyproject.toml with pinned tested dependency lock, minimal CPU core plus optional extras. Start with numpy, torch, scikit-learn, pydantic, pytest, z3-solver, matplotlib; add torchvision, PySAT, Captum, MILP backends and agent SDK as optional. Verify actual package compatibility on target machine before pinning. Prefer simple CLI and artifact files over premature distributed services.

```text
neurolab/
  AGENTS.md                     # owner constraints, proof discipline, workflow
  README.md                     # quickstart, reproducibility, example artifacts
  pyproject.toml
  uv.lock                       # or single equivalent lock system
  .gitignore
  configs/
    datasets/ models/ domains/ interventions/ agents/ experiments/ protocols/
  docs/
    architecture.md             # preserve this handoff
    theory.md                   # definitions, proof obligations, limitations
    experiment_catalog.md
    decisions/                  # ADRs
    progress.md                 # implemented vs planned, measured outcomes
    references.md
  src/neurolab/
    cli.py
    types/                      # typed immutable models and enums
    data/                       # generators, adapters, transforms, split manifests
    models/                     # estimators, PyTorch modules, checkpoint registry
    training/                   # loops, losses, optimizers, reproducibility
    domains/                    # finite/box/constrained encodings, oracles
    verification/               # enumerator, Z3, SAT/BDD, MILP, neural adapters
    explanations/               # sufficient, contrastive, complete, approximate
    diagnosis/                  # bias, robustness, semantic evidence, ranking
    counterexamples/            # transplant, transform, SMT, search, generators
    repair/                     # individual interventions, constrained synthesis
    evaluation/                 # metrics, protocols, statistics, sealed tests
    experiments/                # registry, runner, state machine, selection
    agents/                     # roles, provider adapters, deterministic policy
    memory/                     # ledger, artifact store, lineage
    reporting/                  # plots, Markdown/HTML summaries
  tests/
    unit/ property/ differential/ integration/ regression/ fixtures/
  scripts/                      # bootstrap, run, summarize; thin wrappers
  artifacts/                    # ignored large outputs, manifests exportable
  data/                         # ignored downloads, checksums in manifests
  results/                      # small versioned tables/reports, no giant binaries
  dashboard/                    # later, read-only views first
```

Code style: type hints on public APIs, small functions, explicit dependencies, no giant agent class, no global mutable state or magic constants, domain-specific exceptions, reproducible logging, Ruff lint/format and mypy or pyright. Keep pure mathematical encoders separate from training, provider calls and UI. Do not hide solver UNKNOWN. Avoid unsafe pickle for untrusted files; save state_dict and architecture config, use safe loading supported by installed versions. Hash serialized model states and preprocessing. Stable IDs and schema versions. No hardcoded secret keys; .env.example only. Offline fixtures run CI without network/GPU/API. All tests must be real; no placeholder assertions described as passing.

CLI contract (implement incrementally):
```bash
uv sync
uv run pytest -q
uv run neurolab data build --config configs/datasets/shapes_v1.yaml
uv run neurolab train --config configs/experiments/pilot.yaml --seed 11
uv run neurolab explain --model MODEL_ID --sample SAMPLE_ID --mode exact
uv run neurolab verify --model MODEL_ID --property PROPERTY_ID
uv run neurolab counterexamples --reason REASON_ID --strategy transplant
uv run neurolab repair --parent MODEL_ID --config INTERVENTION_CONFIG
uv run neurolab evaluate --model MODEL_ID --protocol DEV_PROTOCOL
uv run neurolab experiment run --config CONFIG --dry-run
uv run neurolab experiment run --config CONFIG
uv run neurolab agent run --policy deterministic --config CONFIG
uv run neurolab report --campaign CAMPAIGN_ID
```
Document actual implemented commands and flags; tests exercise CLI end to end. Never claim commands exist before code is built.

### 7.1 Core data contracts

Use frozen Pydantic models with schema_version and artifact IDs:
- DomainSpec: feature groups, dtype, finite values/bounds, constraints, encoding version, tie rule.
- DatasetManifest: source, license, split IDs/hashes, generator seed, transform provenance, task oracle version, hidden annotation access control.
- ModelArtifact: architecture, parent, weight hash, config hash, preprocessing hash, precision, class order, training run.
- ReasonArtifact: model/domain/sample IDs, class, literals, subset/minimum flags, verification evidence IDs, extraction algorithm, completeness, elapsed time.
- VerificationResult: property_id, query hash, backend, status, witness IDs, bound/proof type, precision, replay, runtime.
- Defect: reason IDs, hypothesis, semantic validation IDs, severity, status, uncertainty, independent evidence.
- Witness: source, edit mask, reason match, domain check, old model output, truth label provenance, semantic status, split.
- InterventionSpec: method ID, parent, source data IDs, hyperparameters, seeds, resource limit, intended property.
- RunManifest: code commit/dirty diff hash, package/environment info, seeds, CPU/GPU, configs, data hashes, artifact hashes, timing, failures.
- EvaluationReport: protocol ID, candidate IDs, per-group counts, metrics, CI method, verification statuses, selection outcome.
- AgentDecision: role, model/version, prompt hash, tool call IDs, proposed actions, reasoning summary, budget use.
Persist JSON schema + migrations; reject incompatible artifact IDs. Data access roles implemented in the tool layer, not just prompts.

## 8. Dataset and network implementation recipes

### 8.1 D0 — Exact Boolean micro-world (offline, exhaustive)

Start here to obtain undeniable correctness checks and demonstrate reasons, including a planted 3-bit shortcut. 12 binary features: semantic bits 0–7, nuisance bits 8–11. Define label g=(x0 AND x1) OR (x2 AND x3), with remaining semantic bits irrelevant in v1; additional XOR, parity and mixed nonmonotone oracle fixtures. For training, sample balanced labels and condition nuisance bits 8–10 on label: with probability rho (0.95, 0.99, 1), set all three to label; otherwise draw uniformly from nonmatching triples (for rho=1 deterministic). Vary rho across experiments. x11 independent. Enumerate all 4096 assignments for exact function analysis; stratify unique assignments into train/dev/final sets before sampling with replacement. Keep ground-truth oracle for witness validation, not model input and not discovery annotations. Full-domain verification may include final assignments symbolically but never reveal semantic final metrics/labels to agents. Report exhaustive correctness separately from statistical generalization; use alternative generated worlds for independent generalization.

Construct a known shortcut classifier f_bad=(x8 AND x9 AND x10) OR g as verifier fixture. The triple is a sufficient reason for class 1; a feasible opposite-class witness exists. Also construct an exact three-pixel-only classifier over a reserved 8x8 synthetic canvas: classify 1 iff three fixed pixels are 1. Demonstrate its reason is subset-minimal and globally minimum for class 1. This is a hand-built sanity fixture, not evidence that training spontaneously found it. Train independent models on D0 and measure whether they learn the shortcut. Never hardcode the planted coordinates in the discovery algorithm.

Models:
- Boolean truth table / exact DNF / OBDD: oracle and bad classifier fixtures; SAT/BDD/exhaustive comparison.
- Logistic classifier, torch Linear(12,2); captures linear nuisance correlations.
- MLP12: Linear(12,16), ReLU, Linear(16,8), ReLU, Linear(8,2).
- DecisionTreeClassifier(max_depth=4 or 6, min_samples_leaf=5), RandomForestClassifier(n_estimators=20, max_depth=5, random_state=seed).
- Quantized rational MLP: after training quantize weights/biases to dyadic rationals; deploy separate exact evaluator, assess accuracy difference; optionally train with straight-through quantization later. Never silently equate quantized and original models.

Training: balanced 4096 training samples (repeated draws from training split), batch 128, AdamW lr=0.003, wd=1e-4, max 40 epochs, dev early stopping patience 6. Fixed five seeds [11,23,37,53,71]. Store baseline before interventions. Test IID, balanced nuisance, reversed correlation, and full domain. Use same parent and paired seeds for repairs. If learned shortcut absent, report that; change rho/architecture only on development experiments and retain all runs.

### 8.2 D1 — Synthetic visual shapes (offline)

8x8 then 16x16 grayscale images, binary initially. Label 0 = horizontal bar, label 1 = vertical bar; vary position, size and thickness without overlap ambiguity (ensure width/height ratio, reject degenerate samples). Foreground confined to interior; reserved border for nuisance; label oracle is generator metadata plus verified geometric predicate. Additional circle/square, triangle/rectangle, multiple interacting nuisances, XOR of patches. Random translations within allowed canvas, independently sampled clutter restricted to background.

Shortcut families: three isolated border pixels, contiguous 2x2 patch, background intensity, watermark, multiple redundant shortcuts, class-specific corner, pairwise/XOR code. At rho=0.95 choose class-correlated code; at rho=0.5 balanced alternatives; reversed/independent tests. Add legitimate short-reason control where a class truly is defined by one marker, and no-shortcut control. Generator creates provenance and masks for evaluator only. Discover on raw pixels or feature groups, never use mask as discovery hint except in explicitly named oracle baseline. Default 8k train, 1k development, 2k IID test, 2k each independent/reversed shift; unique generator factors across splits where possible, hash duplicates out and report counts.

Models:
- MLP64: Flatten -> Linear(64,32) -> ReLU -> Linear(32,16) -> ReLU -> Linear(16,2).
- MLP256: Flatten -> Linear(256,64) -> ReLU -> Linear(64,32) -> ReLU -> Linear(32,2).
- TinyCNN: Conv2d(1,8,3,padding=1) -> ReLU -> AvgPool2d(2) -> Conv2d(8,16,3,padding=1) -> ReLU -> AvgPool2d(2) -> Flatten -> Linear(16*(H/4)*(W/4),2). Use average pooling initially to simplify piecewise-linear verification.
- optional global-average-pooling CNN and larger width as architecture intervention.
Use logits + cross entropy (no softmax before CE), AdamW lr=1e-3, weight decay=1e-4, batch 128, epochs 30, patience 5. CPU first; same optimizer and update budget across repair arms, validation-based checkpointing with preregistered criterion. Domain binary: 2^64 too large to enumerate; use SMT for tiny MLP, bounded real relaxation for sufficient proof with explicit domain relationship, and SAT encodings for quantized models. Start on small query batches and log timeouts.

### 8.3 D2 — MNIST and Fashion-MNIST

Download official train/test only through documented adapters; preserve original split and license/source metadata. Split train into 80% train, 10% discovery, 10% validation; official test sealed. Optionally reduce first experiments to class 0 vs 1 or 3 vs 8; multiclass next. Use native 28x28, normalized pixel domain recorded precisely. Reserve a padded margin (e.g. 32x32) for synthetic nuisance so labels are preserved by construction. Downsampled 8x8/14x14 or thresholded variants explicitly separate datasets; compare semantic label integrity on resized images. No real test edits used to train.

Train clean, 95% correlated, 99% correlated and reversed nuisances. Fashion-MNIST analogous. Model:
- MLP: Flatten -> Linear(H*W,64) -> ReLU -> Linear(64,32) -> ReLU -> Linear(32,K).
- SmallCNN: Conv(1,16,3,pad=1), ReLU, AvgPool(2), Conv(16,32,3,pad=1), ReLU, AvgPool(2), flatten, Linear(32*(H/4)*(W/4),64), ReLU, Linear(64,K).
- optional binarized or quantized MLP for exact finite modeling.
Batch128, AdamW lr=1e-3, wd=1e-4, 15 epochs with patience 4; no nuisance-destroying random augmentation in the initial baseline unless explicitly tested. For formal queries use tiny models and a stratified fixed subset (e.g. 20 discovery inputs across classes first); increase only after timing study. Larger models: candidate saliency/occlusion plus selective exact or sound bounded verification. Preserve distinction between exact global sufficient, local bounded, and empirical explanations.

### 8.4 D3 — Real vision

Cats vs dogs (public licensed dataset with explicit source, original metadata splits or group-by-source), CIFAR-10, Waterbirds (official split and group labels; background/foreground confounding). Use class-balanced IID and shifted tests, worst-group accuracy for Waterbirds, no group annotations to agents unless in oracle comparator. Initial pilots on controlled margin shortcuts; then natural shortcuts with independently supported labels.
Train small RGB CNN (3->32->64->128 conv blocks, ReLU, average pooling, adaptive pooling, linear K); then pretrained ResNet-18 with separate frozen-backbone and fine-tuned modes. Input 64x64 pilot and 224x224 pretrained. Record normalization; classifier head train AdamW lr=1e-3; whole-network fine-tune lr=1e-4, batch32/64, 10–20 epochs, early stopping. Augmentation variants fixed per arm. Record model provenance and license. Verify only supported subnets, explicit abstractions or local bounds where scalable; no global claim for whole large model without proof. Region-level reason features are fixed groups of raw pixels; latent/concept-level reasons describe a different function/domain.

### 8.5 D4 — Tabular and beyond

Synthetic admissions/fraud oracle (permitted/protected/proxy features, controlled causal/dependency structure), then approved public tabular datasets such as Adult or COMPAS for methodological study, not deployment. Explicit feature encoding and domain, protected-pair feasibility, fairness definitions and dataset limitations. Decision trees, RF, logistic, MLP (d->32->16->K). Test direct independence, group metrics, proxy dependence only under specified causal assumptions, partial/required/exact reasons.
Later text classification with synthetic token shortcuts, NLI/transformer-based classifiers, agent action-selection models with structured inputs. Use controlled token insertions and known labels; do not claim full transformer formal verification. Keep these extensions after vision and tabular foundations; no current medical/finance deployment.

## 9. Mathematical implementation roadmap

### 9.1 Verification backends

V0 exact enumerator: vectorized finite assignments and truth table; enforce domain constraints; return concrete witness or exhaustive count. Cache predictions by model/domain hash; cap domain size.
V1 Z3 for Boolean/integer and small exact ReLU networks: encode affine layer and ReLU as If(a>=0,a,0) in rational arithmetic; logits and tie convention; incremental push/pop for repeated queries; independently replay SAT witnesses. Use finite feature constraints and valid one-hot groups. Restrict unsupported ops; test with exhaustive fixtures. Exact math vs deployment arithmetic distinction in §2.
V2 SAT/BDD: Boolean class formulas for trees, discretized networks and truth tables; compile decision tree paths to formulas, forest vote threshold with cardinality constraints; BDD variable ordering reported. Check truth function equivalence against exhaustive fixtures. Prime implicant extraction via conditioning and quantification; evaluate compression/node counts.
V3 MILP: ReLU big-M with sound preactivation bounds, stable ReLUs simplified, bounded input, binary phases; query class margin; infeasibility only accepted according to sound backend/numerical guarantees. Solver time limits explicit; numerical results qualified.
V4 specialized neural verification (e.g. Marabou, alpha-beta-CROWN): adapter behind same query interface, target supported ops/checkpoints and domain boxes, version pin, compare tiny networks against Z3/enumerator. Local perturbation guarantees distinguished from arbitrary feature variation.
V5 abstraction/refinement: obtain candidate masks via gradients, occlusion, approximate sufficient input subset; prove or refine using backend. A sound overapproximation UNSAT implies property for subset domain; SAT in overapproximation requires witness refinement. Budget-aware portfolio; no false proof from approximation. Study region grouping, bounds and timeouts.

### 9.2 Extraction algorithms

R0 greedy deletion: start all features fixed (valid sufficiency for deterministic input), try removing each feature and query a violation; drop only PROVED, retain REFUTED with witness, retain UNKNOWN but flag minimality unproven. Repeat order variants; certify every single deletion on final set. For finite/group literals, minimality monotonicity supports one pass if all decisive. Never label greedy output globally minimum.
R1 exact smallest reason: implicit hitting set over support differences between x and verified opposite-class inputs. Minimize sum selected feature indicators via MaxSAT/ILP. Ask whether a counterexample agrees on selected features; if SAT add its changed-coordinate set as a hitting constraint; when UNSAT and optimal candidate verified, certify cardinality optimality for the encoded domain. If UNKNOWN, return incumbent/bounds not optimum. For weighted costs, clearly distinguish weighted from cardinality minimum.
R2 enumerate minimal reasons/contrastive sets with blocking constraints or MARCO-style search, cap and completeness indicator; exact disjunction complete reason only when complete. Test brute force on <=12 features.
R3 approximate baselines: integrated gradients (record reference baseline and steps), raw gradients, occlusion, SHAP where applicable, greedy masking, random feature subsets. Evaluate theorem-backed sufficiency separately; zero/mean mask is a single completion, not a universal proof. LIME/Anchors optional; report fidelity/distribution, don't conflate with formal guarantees.
R4 diagnosis ranking: score reason size relative to dimensionality and class, estimated coverage, transfer test failure rate, foreground overlaps if available, label-preservation and verification confidence. Compare ranking against hidden planted masks using precision/recall, not hardcode thresholds. Include multiple alternate reasons and shortcut migration.
R5 general reasons and domain constraints extension: value sets/intervals, domain-aware prime implicants, variable-minimal reasons; prove monotonicity and define admissible weakening before implementing. No naive substitution of feature literals.

### 9.3 First worked exact repair calculation

On f_bad=(a AND b AND c) OR g(x), pick a semantic class-0 input with a=b=c=1. It is misclassified 1; the triple is sufficient for 1 even though it does not determine g. Forbid that specific sufficiency by finding a feasible z with triple fixed and repaired prediction 0. Symbolic baseline can directly replace f_bad by g (oracle upper bound); more realistic learner only sees labeled witnesses. Train MLP on examples generated from the reason. Verify original triple via D AND triple AND f_new!=1. SAT with replay is proof that this particular reason is broken; it does not prove all shortcuts eliminated. Assess a stronger paired invariance property for all nuisance settings, plus new sufficient reasons and held-out accuracy. Compare against a repair with matched randomly chosen training examples.

## 10. Intervention implementations (each separate, selectable, tested)

All methods use same parent checkpoint for paired comparisons, immutable data lineage, matched training update/data/compute budgets as far as possible. Optimize on development only. Use a registry, not if-else spaghetti. A repair returns new ModelArtifact + training report, never edits parent.

I0 no repair: frozen baseline.
I1 standard continued training on original data; same optimizer resets or restores across arms as declared.
I2 matched random augmentation: random feasible edits of equal size/frequency, label preserved; independent random locations, not explanation-guided.
I3 targeted counterexample training: CE on original plus verified opposite-label transplanted examples. Ratio 0.1/0.25/0.5 augmented to original batches; sampler records class balance. Test one witness vs diverse witnesses. Start 5–10 repair epochs, lr=baseline lr/10 or same grid for all arms.
I4 targeted label-preserving augmentation: perturb suspicious pixels/features, same label; reserved margin or oracle validation. Combine I3 and I4 as separate factorial arm.
I5 Right-for-Right-Reasons gradient penalty: compute gradient of class log-probability (or document chosen scalar) wrt standardized input; minimize squared norm on rejected mask, create_graph=True for parameter gradient; CE + lambda * mean masked squared grad. Implement toy analytic test; lambda grid [0.01,0.1,1,10] after scale logging. Compare against random mask and known mask oracle. No assurance of global independence from gradient penalty.
I6 consistency: compare logits/probabilities on paired valid transformations; symmetric KL or JS (numerically stable) or squared logit difference, CE on labeled inputs, lambda grid [0.1,1,5]. Distinguish invariance of predictions vs logits.
I7 contrastive representations: intermediate embedding projection normalized; InfoNCE/supervised contrastive with same semantic instance and altered nuisance as positives, other classes negatives; temperature 0.1/0.2; CE+lambda contrastive. Avoid false-negative pairs and leakage. Compare non-targeted positives.
I8 adversarial training: projected-gradient search within permitted nuisance mask, L_inf constraints, 5/10 steps, step size budget/4; verify clipping/domain. For binary nuisance use discrete search. Compare generic PGD at matched compute, and do not assign original label if perturbations can change semantics.
I9 influence-function analysis: estimate contributions of training samples to a witness loss via inverse-Hessian-vector product (damped CG or LiSSA) or TracIn checkpoint gradient dot product; log approximation instability. Validate top-ranked items by actual remove/upweight retraining vs random. Use only training examples, no test gradients. Small datasets first.
I10 layer-level repair: head-only, last block, full model, targeted weights based on gradient/influence localization; freeze parameters explicitly and test which changed. Compare parameter distance and retained behavior.
I11 minimal symbolic/classifier repair: for Boolean finite domain introduce output variables F_z, encode required/forbidden reason and invariance clauses; weighted MaxSAT objective minimize changed outputs plus label errors and/or model size. Synthesize truth table or decision rule/tree under restricted template. Compare exact optimum to greedy fixes. For decision trees optimize leaf labels first, then splits at fixed candidate thresholds under depth budget. Preserve feasibility and return optimality status.
I12 constrained neural weight repair: fix early layers; for last linear layer impose margin constraints on validated finite witnesses and preserved examples; solve convex QP/LP (L2/L1 distance, slack only for soft constraints). Verify on full supported domain, counterexample-guided loop. For multiple layers use restricted MILP/SMT or gradient surrogate; no promise of scalable exact optimization. Compare parameter norm vs prediction drift.
I13 CEGIS/CEGAR repair: check target specification, generate violation, add labeled or relational constraint (do not invent ground truth), optimize candidate, repeat until proof/limit; ensure counterexample replay and track oscillations/unsatisfiable specs. A universal required reason uses violating examples; forbidden sufficiency is existential, one corrected feasible witness suffices. Keep independent generalization checks.
I14 architecture interventions: remove nuisance channels only with justified domain knowledge (oracle comparison); global pooling, concept bottleneck with independently labeled concepts, regularize representation, dropout, capacity changes. Evaluate clean performance, concept leakage and actual verification. If changing feature space, old property must be translated or stated not comparable.
I15 domain randomization and reweighting: balance nuisance groups if known, worst-group objective/group DRO comparator, resampling and independent environmental shifts; mark group info access. Strong non-agent comparator.
I16 generative augmentation: inpainting/segmentation, optional diffusion; enforce pixel constraints and semantic validation; compare against simple transplant and random generation under matched counts and cost.
I17 hybrid: combinations CE + witness CE + gradient + consistency + preservation (teacher logits on known-good replay pool), factorial ablations. Do not assume more terms better.
I18 agent-proposed novel algorithm: proposal schema includes hypothesis, equations, implementation plan, expected failure mode, tests, compute cap, comparator. Implement in an isolated module and review before registration. Compare against best fixed method, not only weak baseline. New research hypotheses encouraged; no dynamically executed untrusted code.

Record separate optimization objective and verified property. Suggested combined loss L_task + lambda_ce L_witness + lambda_r L_reason + lambda_cons L_consistency + lambda_pres L_preservation. Normalize each component, log gradients/scales and coefficients; cross entropy remains primary unless explicit constraint optimization. Hard constraints must be separately verified.

## 11. Full experiment catalog (51 core experiments, plus method variants)

Preserve the original eight families. Each row describes a question, execution and criterion, not a claimed result. IDs stable. Config records dataset, model, seed list, discovery budget, intervention, baseline, metrics, and acceptance criteria. Use smaller pilot sizes before scaling.

| ID | Experiment | Design / comparison and main output |
|---|---|---|
| A1 | Three-pixel reproduction | Hand-built fixture then trained D1/D2; verify size and minimality; distinguish fixture from learned result |
| A2 | Hidden pixel shortcut | D1 blind discovery vs random and mask oracle; overlap/transfer rate |
| A3 | Background shortcut | D1/D3; foreground/background reason transfer; shifted accuracy |
| A4 | Interacting shortcuts | XOR/redundant patterns; enumerate multiple reasons and interaction coverage |
| A5 | Natural shortcuts | Clean conventional real models; independently validated witnesses; report uncertainty |
| A6 | Approximate vs exact | R0–R3; faithfulness, runtime, verified sufficiency, unknowns |
| B1 | Multimodal diagnosis | Reason images plus context vs deterministic ranker; blinded truth labels; precision/recall |
| B2 | Legitimate compact reasons | Short true rule, constant and nuisance control; false alarms |
| B3 | Correct predictions | Compare diagnosis yield among correct vs erroneous predictions; matched inputs |
| B4 | Verification benefit | Agent-only hypothesis baseline vs tool-verified pipeline; confirmed false claims and abstentions |
| B5 | History | Same frozen tasks, with/without prior development memory; success per budget |
| B6 | Agent specialization | Single generalist vs team vs deterministic; matched tools/tokens/time |
| C1 | Preserve reason/flip class | Transplant, exact matching and independent oracle; confirmed witnesses per attempt |
| C2 | Change reason/preserve class | Valid perturbation; prediction consistency and sensitivity |
| C3 | Constraint generation | Solver vs random feasible sampling; yield and diversity |
| C4 | Generative counterexamples | Inpainting/diffusion vs simple edits; semantic validity, cost and repair effect |
| C5 | Guided vs random | Equal budgets/samples; failure discovery and held-out repair |
| C6 | Sample efficiency | 1/5/20/100/500 witnesses; reason invalidation and learning curve |
| D1 | Witness retraining | I3 vs I0/I1/I2 |
| D2 | Guided augmentation | I4 vs I2 |
| D3 | Gradient regularization | I5 vs random/true masks, CE |
| D4 | Consistency | I6 vs independently labeled augmentation |
| D5 | Contrastive representation | I7 vs CE with same pairs |
| D6 | Influence-based edits | I9 vs random and full training |
| D7 | Layer fine-tune | I10 variants vs matched full model |
| D8 | Weight repair | I12/I13 vs unconstrained updates, I11 for discrete |
| D9 | Architecture | I14 vs same-data baseline and group DRO |
| D10 | Hybrid | I17/I18 factorial ablation vs best individual |
| E1 | Original reason elimination | Re-query exact property on every checkpoint; witness replay |
| E2 | Protected dependence | D4 two-copy verification before/after, group metric separately |
| E3 | Required reasons | Synthesis/repair with partial hard constraints and feasibility controls |
| E4 | New reasons | Re-extract on frozen audit inputs; detect alternative shortcuts |
| E5 | Local vs global | Correct one witness vs all-domain property; coverage and timeouts |
| F1 | Single vs iterative | Equal total updates/witness budget; rounds 1–3 |
| F2 | Shortcut migration | Redundant nuisances; track reason sets and hidden masks |
| F3 | Cumulative progress | Round-wise independent development curves, proof statuses and cost |
| F4 | Plateau | Stopping policies; marginal improvement per unit cost |
| F5 | Forgetting | Retained predictions, per-class/group regression and replay |
| F6 | Learned intervention selection | Fixed policy vs history retrieval vs adaptive strategy on held-out tasks |
| G1 | Model families | Decision tree, RF, MLP, CNN; same task and property |
| G2 | Synthetic to natural | D1/D2 to D3; verified vs empirical limits |
| G3 | Binary to multiclass | Same methods, tie rules and per-class coverage |
| G4 | Discrete vs continuous | Different domains, compare only matched properties |
| G5 | Images vs tabular | D1/D4; reason constraints and data semantics |
| G6 | Transformers | Controlled token shortcut, selective verification, no unsupported proof |
| H1 | Hypothesis novelty | Agents propose testable hypotheses; independent confirmations |
| H2 | Custom objective | Typed proposals, tests, ablations vs strongest fixed alternatives |
| H3 | Next experiment selection | Adaptive vs random/fixed order under compute cap |
| H4 | Reusable strategies | Train history on task families; evaluate on unseen families |
| H5 | Unexpected outcomes | Inject solver timeouts, noisy labels, conflicting constraints, migration; correct diagnosis |
| H6 | Autonomous campaign | Full tool-using team vs human-curated/fixed policy, cost and valid improvements |

Additional cross-cutting studies: exact prime-implicant matching vs direct oracle synthesis; robustness changes via necessary reasons; monotone vs nonmonotone classifiers; domain constraints and proxy fairness; influence functions vs data attribution; solver scaling and architecture size; information acquisition when domain oracle cannot validate examples. These are not extra mandatory first-run tasks. Register follow-up experiment IDs and hypotheses before execution.

## 12. Evaluation protocol and success metrics

Partition sources before augmentation into train, discovery (agents inspect and generate training witnesses only if designated as repair pool), development selection, and sealed final evaluation. Optional split discovery further into repair-source vs independent audit. Frozen final sample IDs, labels, test configs and hashes accessible only to evaluation harness, not agent tools. Final run once per committed campaign; any subsequent tuning creates a fresh held-out campaign. Synthetic worlds can generate new seeds for independently sampled evaluation; don't mistake evaluating on all known truth table points for unseen empirical data.

Metrics:
- IID accuracy, balanced accuracy, macro F1, per-class precision/recall, calibration (ECE/Brier optional).
- Independent/reversed shortcut shift and worst-group accuracy; per-group counts.
- Valid witness discovery rate, semantic rejection/unknown rate, average queries, diversity.
- Formal property counts PROVED/REFUTED/UNKNOWN/ERROR with denominators, solve time and coverage. Original forbidden sufficiency eliminated when REFUTED for the sufficient claim; required sufficiency holds when PROVED. Don't aggregate opposite meanings without normalized constraint acceptance.
- Reason size distribution, minimum vs subset-minimal rate, alternative reason counts/completeness, reason overlap with oracle and empirical coverage.
- Prediction drift on preservation pool, parameter distance, model complexity, per-class regressions.
- New defect count, recurrence, shortcut migration and correction per round.
- Runtime, GPU/CPU hours, solver calls/timeouts, token usage, dollar cost where available.
- Agent tool validity, actionable hypothesis yield, intervention selection quality, cost-normalized improvement, abstention correctness.

For each method use 5 paired seeds by default; pilot 1–2 for smoke only, never report them as full study. Report individual seed results plus mean/std and paired bootstrap CI (resample independent source units, and avoid pretending multiple edited copies are independent); use paired differences across seed/task as appropriate and disclose limited sample size. Avoid ranking tiny noisy differences; multiple comparisons exploratory, use correction if making confirmatory claims. Record all failures and not just successful seeds. Compare equal training updates, examples and/or actual compute; if budgets cannot match, report tradeoff curves rather than pretending equal.

Default development acceptance policy, adjustable *before* campaign: verified target behavior improvement (reason refuted or required property proved where applicable), no severe regression (clean accuracy drop <=2 percentage points vs parent as pilot engineering tolerance), improved OOD/worst-group accuracy or reduced confirmed failure rate, no newly confirmed critical regression on audit suite, within budget. Where formal checks UNKNOWN, state partial empirical success only, not verified repair. Pareto candidates may be retained instead of scalar ranking. Never force a positive outcome. Predeclare thresholds with config and keep unchanged during comparison.

## 13. Testing strategy and invariants

- Truth-table tests: constant, AND/OR, XOR, redundant terms, nonmonotone, infeasible domain, tie logits, legitimate one-bit reason, conflicting rules.
- Differential test exact enumeration vs Z3 vs SAT/BDD on hundreds of random small networks/trees/Boolean functions; zero unsound proofs accepted. Verify every witness, minimality and cardinality against exhaustive oracle where small.
- Property tests: adding fixed literals preserves sufficiency if feasible; weakening can destroy sufficiency; minimal contrastive/sufficient hitting-set duality on supported domains; every certified reason contains instance; nonempty domain.
- Perturbation tests: invalid edits rejected, split leakage prevented, equality and domain membership checked, original source IDs preserved.
- Training tests: gradients finite, losses nonnegative where applicable, only intended layers update, identical seeds reproducible within hardware limits, checkpoint load round-trip predictions match, actual updates occur.
- Repair tests: exact synthetic fixture repaired via direct truth table optimization; neural optimizer test on simple feasible data; verify original reason again, don't assert neural repair success on every random seed.
- Orchestration tests: mock provider returns invalid schema, fake proof claim, forbidden test access, tool failure, timeout, duplicate job, budget exhaustion and resume. Deterministic policy runs full pipeline without key.
- Integration: from generator through training, explanation, witness, repair, evaluation and report using one CLI command. Include actual artifact paths/hashes and result status.
- Reproduction: independent fresh rerun of selected pilots from manifest; compare deterministic results or documented tolerance. Regression snapshots for core proofs, not brittle floating-point accuracy.
- CI: fast CPU smoke on each commit; slower solver/campaign tests explicitly marked. Never silently skip required verification tests.

## 14. Delivery roadmap and gates

### P0 — Repository bootstrap (first commit)
Create project layout, typed contracts, configs, CLI, tests, artifact ledger, deterministic seeds and README. Generate D0/D1 dataset offline. Implement exact enumerator and known Boolean fixture, class/tie semantics and proof status. Record environment and available GPU. Gate: installation, lint, unit tests, reproducible fixture; no API calls.

### P1 — Formal mathematical core
Implement R0/R1/R2 and contrastive explanations, domain feasibility, Z3 rational MLP/tree encodings, bias witnesses, robustness. Differential tests against exhaustive fixtures. Implement simple reason specification validation. Gate: zero unsound proof claims, known minimal 3-bit reason and valid semantic opposite label witness, exact cardinality result. Report unknown separately.

### P2 — First actual neural experiments
Train D0 MLP and D1 TinyMLP for planted and clean controls. Run A1/A2/A6, C1/C2/C5, D1/D2/D3/D4 pilot, E1/E5, F2. Train actual checkpoints, run verifier within bounded budget, measure pilot results. If model fails to learn planted reason, don't fake: inspect correlations, reason sets, model capacity and train additional predeclared development configs. Gate: report measured baseline and repair results including negative runs, at least one verified reason in a trained model for full demonstrator (if unattainable report blocker), at least two trained interventions. No agent dependency.

### P3 — Expanded repair library
Implement I7–I15, exact reason alignment on D0, constrained last-layer repair, symbolic MaxSAT optima, CEGIS, influence-function tests. Add D2 and formal/approximate scaling. Run C6/D5–D10/E2–E4/G1/G3/G4. Gate: comparable budgets, real curves, reproducible checkpoints; model-family-specific proof semantics documented.

### P4 — Agent tool layer
Expose typed tools around completed engine. Deterministic agent simulator selects preset strategies; optional LLM adapters and role prompts that explicitly reject unverified claims. Run mock tests offline. Once owner supplies budget/API, run B1–B6 with independent evaluation. Gate: tool results exactly correspond to stored artifacts, no proof/status override, no holdout leakage, bounded runs and actual agent logs. Agent autonomy is not measured by impressive text.

### P5 — Autonomous experiment campaigns
PI chooses next hypotheses, runs competing repair branches, evaluator filters, memory indexes negative results. Run F1–F6/H1–H6. Compare agent vs fixed policy under matched budget; evaluate on unseen tasks. Gate: a complete campaign autonomously runs with reproducible observed outcomes and stops on ceilings; no success claim if no improvement.

### P6 — Real datasets and scalability
D3/D4, CNN and pretrained models, specialized verification, generative counterexamples, natural shortcuts, G2/G5/G6. Scale only after pilot metrics and timeouts reviewed. Gate: report separate formal and empirical claims, valid independent labels, shift metrics and compute costs. Larger-scale jobs require budget approval.

### P7 — Interactive lab
Read-only dashboard first (Streamlit or FastAPI + Next.js when needed): real dataset/model selection, images with reason overlays, proof query/status, counterexample lineage, parent/candidate metrics, training curves, experiment tree, agent tool activity, negative results and export. Later manual commands and authorized autonomous campaigns. No fake data presented as real; demonstration fixtures clearly labeled. Access controls separate development/final results. No dashboard prerequisite for scientific core.

## 15. Immediate Claude Code execution checklist

1. Inspect existing directory and instructions; create new repository locally only if empty/new. Preserve owner artifacts. Choose repo slug **reasonforge** (working product name ReasonForge; NeuroLab remains descriptive working label). Do not assume GitHub availability or push.
2. Copy this spec into docs/architecture.md, derive AGENTS.md with immutable scientific rules, create progress ledger and ordered issues. Record design decisions and working assumptions.
3. Implement CPU-only P0 and P1; use exact synthetic fixtures without web or credits. Run tests; record full commands and outputs.
4. Build D0 and D1 pilot configs, actual PyTorch training and checkpoints; run baseline. Extract reasons blind, verify and produce semantic witnesses. If unknown, log and try smaller supported model/domain, clearly separated.
5. Implement I0/I1/I2/I3/I4/I5/I6 and compare at least I3 and I5 with controls from same parent. Reverify original reasons, measure independent development shift and clean data. Report negative and unknown results.
6. Produce results/pilot/report.md with actual numbers, plots, proof statuses, counterexample images, hashes, and next research questions. Include seed-level tables; do not fill examples with fictional values.
7. Continue toward P3 using gates; do not skip foundational tests to prematurely launch agents or build frontend. Report blockers and budget needs explicitly. Owner wants extensive experimentation, not just infrastructure.
8. For each experiment, commit code/config/tests and lineage locally when permitted; track uncommitted diff hash if not. Never overwrite original baseline or change frozen protocols silently.

Suggested first config (illustrative template; validate schema and implement):
```yaml
campaign_id: pilot_d0_v1
dataset: boolean_world_v1
model: mlp12
seeds: [11, 23, 37, 53, 71]
shortcut_rho: 0.99
discovery:
  max_instances: 20
  method: greedy_then_hitting_set
  solver_timeout_s: 10
  max_queries_per_instance: 100
repair:
  methods: [no_repair, continued_training, random_augmentation, witness_ce, targeted_augmentation, gradient_penalty, consistency]
  epochs: 5
  learning_rate: 0.0003
  max_witnesses: 100
  max_rounds: 1
evaluation:
  protocol: dev_shift_v1
  clean_drop_tolerance_pp: 2
  sealed_final: false
agents:
  policy: deterministic
  api_budget_usd: 0
```
First smoke run can override seeds to [11] with campaign_id suffix _smoke and smaller size. Full pilot after smoke. Config examples are proposed and may need implementation-specific keys; document deviations.

## 16. References and context from prior discussions

These references are starting points carried forward from the prior analyses, not a new exhaustive novelty review. Read primary papers before reproducing particular algorithms; do not claim novelty or exact benchmark comparison without checking original method details. Our objective is a capable project, whether techniques are existing, modified or new.

- Darwiche & Hirth, *On the (Complete) Reasons Behind Decisions*: https://link.springer.com/article/10.1007/s10849-022-09377-8 — formal complete and sufficient reasons / bias.
- Ignatiev et al., *Abduction-Based Explanations for Machine Learning Models*: https://alexeyignatiev.github.io/assets/pdf/inms-aaai19-preprint.pdf — formal explanations including neural classifiers.
- Gorji et al., *Sufficient Reasons in the Presence of Domain Constraints*: https://mlanthology.org/aaai/2022/gorji2022aaai-sufficient/ — domain-aware reasoning.
- Ross, Hughes & Doshi-Velez, *Right for the Right Reasons* (2017): https://arxiv.org/abs/1703.03717 — input gradient constraints and discovering alternative rules.
- Teso & Kersting, *Explanatory Interactive Machine Learning* (2019): https://ml-research.github.io/papers/teso2019aies_XIML.pdf — explanation corrections converted into counterexamples.
- *Right for Better Reasons* (2021): https://mlanthology.org/aaai/2021/shao2021aaai-right/ — influence-based constraints.
- *Towards Formal XAI: Formally Approximate Minimal Explanations of Neural Networks*: https://link.springer.com/chapter/10.1007/978-3-031-30823-9_10 — neural explanation scaling.
- *Learning with Explanation Constraints*: https://arxiv.org/abs/2303.14496 — learning with explanation requirements.
- *Repairing Decision-Making Programs Under Uncertainty*: https://pages.cs.wisc.edu/~sdrews/publication/cav17/ — constrained classifier/program repair.
- *Efficient Counterexample-Guided Fairness Verification and Repair of Neural Networks*: https://www.ijcai.org/proceedings/2025/42 — counterexample-guided verified repair.
- Koh et al., *Concept Bottleneck Models*: https://proceedings.mlr.press/v119/koh20a.html — concept-level architectures.
- *Explanation-based Finetuning Makes Models More Robust to Spurious Cues*: https://aclanthology.org/2023.acl-long.242/ — explanation supervision and shortcut robustness.
- Dembinsky et al., *Right for the Wrong Reasons? Evaluating Plausibility and Behavioral Change in Explanation-Guided Learning*: https://arxiv.org/abs/2611.14134 — behavioral improvements vs plausible explanations; prior search identified this preprint, verify details before formal citation.
- UCLA course material: XAI-Lec-1, XAI-Lec-2, XAI-Lec-3, Arithmetic-Circuits-2026; consult owner-provided slides for formal definitions and examples. Prior supplied text analyses are the source of the architecture and research agenda here.

## 17. Project identity

**Recommended repository name: reasonforge**. Human-facing name: **ReasonForge**. Tagline: *Formal explanations into better learning*. It conveys reverse-engineering learned decision logic and forging improved classifiers using verified evidence, rather than suggesting a generic agent playground. More explicit alternatives: formal-model-repair, reason-repair-lab, neurolab-xai. The recommended slug is a local naming proposal, not a claim of trademark or GitHub namespace availability.

Final guiding rule: mathematics determines what is established; agents decide what to investigate and how to use the established results; independently measured evidence determines whether a classifier is better.
