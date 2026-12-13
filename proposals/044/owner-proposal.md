# ReasonForge — External Discovery Campaign (proposed Decision 044)

**Status:** DESIGN ONLY — no experimental run authorized or performed by this document.
**Baseline:** preserve scientific baseline `06705f7`, all 79 research families, and Decision 043 closure.
**Mission:** Establish whether formal inclusion-minimal explanations confer an independent, reproducible advantage in discovering real, semantically valid model failures, and characterize the boundary conditions and mechanisms of that advantage.

## 0. Operating contract: one authorization, meaningful batches

After owner authorizes a bounded batch, agent may independently write harnesses, run approved experiments, diagnose routine issues, and progress through predetermined branches without per-experiment review. Commit protocol and immutable manifests before any confirmatory output is viewed. Report only at batch end, or on material blockers. Do not reinterpret a failed preregistered gate; label follow-up analysis exploratory. Existing sealed and official evaluation sets remain inaccessible. No paid API, credentials, cloud training, human recruitment, public release, or license-restricted downloads without separate consent. No code changes to frozen original work; new work in a separate branch/directory. Preserve complete negative results, seeds, environment specs, data provenance, hashes, logs and per-method computation.

**Escalate only:** data/security/privacy issues; third-party usage or consent requirements; paid costs; modifying official/frozen files; benchmark contamination; material change in hypothesis/primary metric/holdout; inability to obtain independent ground truth; substantial budget overrun; publication (including sharing artifacts before required reviews). Otherwise document decisions in a deviation log and continue.

**Scientific stages:** exploratory development → pilot calibration → freeze protocol → independent confirmation → audit/synthesis. Never use confirmatory examples to select features, thresholds, transformations, or baselines.

## 1. Benchmark design and candidate sources

- **Speech primary candidate:** Google Speech Commands v2, 105,829 recordings (published source); model predicts spoken command. Important: directory labels and speaker intent are not a substitute for blinded *perceptual* verification of perturbed recordings.
- **Receipts primary alternative:** SROIE (ICDAR scanned receipts), CORD (receipt images with structured semantic labels); determine whether a field is truly a grand total via independent annotations/receipt semantics, not just arithmetic.
- **Third candidate, optional:** camera-trap species clips/sequences; lower priority because intervention validity and wildlife taxonomy adjudication are expensive.
- Benchmark eligibility: obtainable rights, immutable split provenance, independent ground-truth path, realistic transformations, manageable model inference, meaningful formal predicates, and feasible comparison baselines.
- Use separate development/confirmation sources when practical, not merely random splits that leak speakers, stores, layouts or recording sessions.

## 2. Definitions

**Verified discovery:** an example where model prediction is wrong under independent adjudication, the transformation is valid in the original modality, and a separate replay reproduces the failure.

**Mathematically valid but semantically invalid:** solver or feature-space constraints are satisfied, but real spoken intent or document content has changed; must never count as a verified discovery.

**Review efficiency:** verified distinct failures per fixed blinded human review budget among matched candidate pools.

**Search efficiency:** verified distinct failures per fixed model-query / compute budget from scratch.

**Novelty:** nonduplicate parent, speaker/document, failure mechanism, and/or error class; report every definition separately.

**Fairness:** equal candidate access and model queries for comparable algorithms; report solver time, extra calls, and annotation cost. Report unmatched-budget analyses separately.

**Statistical units:** independent speaker or store/merchant/document source and trained parent model, not the number of correlated generated perturbations. Cluster/bootstrap by primary unit; prefer paired designs, fixed effects when feasible, and interval estimates.

## 3. Forty-experiment register

### Wave I — feasibility, leakage, and semantic definitions (E01–E06)

**E01 Dataset licensing and provenance audit.** Check source terms, version/hash, train/dev/test partitions, duplication, speaker/store overlap. Output eligibility table. Discovery possibility: benchmark cannot support a clean independent holdout.

**E02 Model feasibility screen.** Test two genuinely different offline architectures per modality using development samples only; record latency, baseline accuracy and confidence calibration. No performance-driven cherry-picking. Discovery: target too inaccurate or too robust to offer informative flips.

**E03 Formal-variable semantics.** Define audio predicates (phoneme/energy/temporal/acoustic properties) and receipt predicates (field identity, layout relation, amount/tax/line items). Specify one-to-one physical interventions and counterexamples to that mapping. Discovery: representation non-faithfulness.

**E04 Intervention contract tests.** For each transformation family, state invariants, expected semantic effects, constraints, and how original-medium replay checks them. Include intentionally invalid transformations as controls. Discovery: formally valid edits that secretly alter meaning.

**E05 Independent adjudication dry run.** Blind two human/independent readers or use existing authoritative references for a small development sample; record agreements, abstentions, adjudication burden. Do not recruit without authorization. Discovery: purported labels are ambiguous.

**E06 Paired-pool construction and leakage scanner.** Fixed scripts for deduplication by source, audio fingerprint/perceptual hash, near-duplicate and speaker/store provenance. Discovery: apparent independent gains driven by replicated examples.

**Wave gate I:** Continue only if at least one modality supports legally usable samples, independently checkable transformations, reproducible model errors, and an untouched holdout. If not, stop with a negative feasibility report; do not fabricate a benchmark.

### Wave II — formal search mechanism and honest baselines (E07–E14)

**E07 Faithfulness of formal encoding.** Compare solver-predicted valid modifications against exact original-medium evaluation; measure false validity rate.

**E08 Inclusion-minimality vs size-only.** Exact inclusion-minimal, matched L0 random, and globally shortest solutions under equal access.

**E09 Candidate-space coverage.** Count reachable failures by search method, report discovered vs known exhaustive census where domains are small.

**E10 Opposing-margin and gradient alternatives.** Strongly tuned *development-only* search baseline with equal inference/compute accounting.

**E11 Candidate ordering.** Ask whether formal search generates better candidates or merely ranks an otherwise identical pool better; separate candidate generation from review prioritization.

**E12 Necessity of explanation minimality.** Remove one chosen predicate at a time and check whether validity/counterexample property persists; quantify violations.

**E13 Search budget curves.** Plot verified unique failures vs model queries, wall time, and reviewer minutes, rather than one endpoint.

**E14 Architecture sensitivity.** Compare across independently trained architectures and random seeds; test whether formal advantage is tied to a particular classifier surface.

**Wave gate II:** If solver variables do not faithfully map to real interventions, do not claim a real-world formal discovery benefit. Continue only with explicitly labelled representation research or switch modality.

### Wave III — speech intervention families (E15–E22)

**E15 Realistic additive noise.** Stationary/nonstationary noise under constrained SNR ranges calibrated only on development.

**E16 Room and device channel.** Convolutional room impulse response and microphone response, check utterance semantics remain intelligible.

**E17 Timing and rate.** Small time stretching/shifts without destroying phoneme identity; quantify human disagreement.

**E18 Pitch and spectral constraints.** Controlled pitch/formant modifications, mark implausible transformations.

**E19 Command-confusability map.** Record lexical confusions (e.g., pairs whose acoustic boundaries overlap); distinguish inherent ambiguity from model failure.

**E20 Speaker-held-out analysis.** Separate speakers, microphones, sessions; measure whether discoveries transfer to unseen speakers.

**E21 Over-the-air replication subset.** Where equipment/authorization available, replay selected clips; track digital-only vs physically replicated failures. Never count physical realism without a physical test.

**E22 Blind listening audit.** When consent and reviewers available, assess speaker intent separately from listener perception and prediction; report disagreements and abstentions.

**Wave gate III:** A spoken-command result is only semantically verified if the independent perception criterion is passed. Metadata labels alone do not qualify perturbations.

### Wave IV — receipt intervention families (E23–E30)

**E23 Total-field taxonomy.** Enumerate subtotal, balance due, tax, paid amount, change, grand total, service charge and currency; independent reviewer labels.

**E24 OCR degradation.** Blur, noise, perspective and low contrast, with all original digits still independently readable; else mark ambiguous.

**E25 Layout-preserving changes.** Translation, crop margin, background, mild rotation; verify line associations and totals remain unchanged.

**E26 Distractor-field interference.** Insert or reposition semantically irrelevant nonfinancial text in *synthetic derivatives* of development receipts, clearly label synthetic manipulation; ensure it doesn't create misleading financial meaning.

**E27 Multi-total ambiguity.** Model errors on receipts with multiple plausible total-like amounts; abstain when authoritative total cannot be determined.

**E28 Arithmetic consistency.** Compare extracted totals with item and tax calculation, documenting discounts, rounding, and gratuity exceptions.

**E29 Store/layout generalization.** Group split by merchant/template, not individual image; test how shortcut discovery transfers.

**E30 Cross-OCR and end-to-end pipelines.** Distinguish OCR failure from semantic field selection failure; evaluate both pipelines separately.

**Wave gate IV:** Only count failures for which intended extracted field and visual content are independently decidable; do not use arithmetic as an automatic gold oracle.

### Wave V — scientific stress tests and independent confirmation (E31–E36)

**E31 Blind matched-candidate review efficiency.** Identical candidate pool, randomized method identities, independent adjudicators, fixed annotation budget.

**E32 Equal-model-query search efficiency.** Start from identical allowed data, fixed query caps, separate solver time, tune nothing after confirmation starts.

**E33 Counterexample mechanism taxonomy.** Cluster and manually characterize failures by genuine semantic mechanism vs annotation/representation artifacts; report discovery coverage, not just raw count.

**E34 Disagreement sensitivity.** Recalculate effects under strict unanimous human validity, majority validity, and excluding ambiguous cases; choose primary rule before confirmation.

**E35 Negative controls and falsification.** Null transformations, shuffled explanation relationships, deliberately invalid edits; if these score comparably to formal methods, flag leakage or metric artifacts.

**E36 Replication across data sources.** Confirmation on a new speaker cohort or receipt template source; no retuning; record transfer failures faithfully.

**Wave gate V:** Make confirmatory claims only when independent semantic validity holds and at least one predeclared primary efficiency metric improves with uncertainty accounting. A failure is a meaningful result; no redesign on that holdout.

### Wave VI — theory, limits, and paper-ready synthesis (E37–E40)

**E37 Formal explanation existence.** Determine whether some realistic intervention sets lack any source-faithful contrastive explanation; construct certificates in tractable discrete subdomains.

**E38 Robustness versus coverage.** Test whether explanations condition away difficult environments; require positive support in meaningful strata, document infeasibility.

**E39 Causal shortcut probe.** Where possible, intervene on a suspected spurious attribute while preserving verified task content; distinguish sensitivity correlations from causal shortcut evidence.

**E40 Independent reimplementation and final audit.** Re-run a random subset of hashes, classifications, validity constraints, and reported results with an independent script; publish a claims table with supported, unsupported, falsified, and unknown outcomes.

## 4. Candidate discoveries (hypotheses, not expected results)

H01: Inclusion-minimality boosts verified failure yield per model query under physically valid perturbations.
H02: Inclusion-minimality advantage vanishes when the formal predicates fail to align with perceptual semantics.
H03: Formal methods increase precision under a fixed human-review budget but not total search yield.
H04: Formal methods uniquely uncover low-margin-independent failures missed by gradient or confidence ranking.
H05: The apparent advantage disappears after deduplicating speakers, merchants, or failure mechanisms.
H06: Globally shortest solutions underperform inclusion-minimal alternatives because they concentrate on a narrow failure mode.
H07: Some formal counterexamples are impossible to realize in physical inputs; representation feasibility becomes the bottleneck.
H08: Acoustic recognition failures correlate with human ambiguity, undermining a naive model-error definition.
H09: Spoken-command discovery transfers digitally but fails over-the-air.
H10: Audio transformations expose architecture-specific vulnerabilities rather than general weaknesses.
H11: Receipt failures come from wrong field semantics, rather than OCR misrecognition.
H12: Arithmetic constraints improve verification precision but can be misleading on discounts/refunds/tips.
H13: Merchant/template group splits eliminate an apparent discovery advantage.
H14: Formal validity and operational realism are independent; high formal yield can coexist with low practical yield.
H15: More formal explanation coverage conflicts with cross-environment robustness.
H16: Some realistic source-faithful formal explanations are provably infeasible.
H17: Strong conventional search closes the gap once search budget and human review are genuinely equalized.
H18: Differences are driven by model architecture and parent difficulty, not a globally superior method.
H19: Source-independent verification has meaningful rates of undecidable or disputed examples.
H20: The best outcome is a validated negative result defining when formal discovery should *not* be used.

## 5. Resource strategy (illustrative planning ceilings — require owner approval)

- **Batch 0: protocol and infrastructure, E01–E06.** No paid API, no human recruitment. Dry runs only on openly accessible development sources. Target ≤ 2 days local engineering; no external inference budget committed.
- **Batch 1: formal mechanism, E07–E14.** Budget proposal ≤ 1,000 model-query-equivalent calls per method per development modality, ≤ 24 local machine-hours. Measurements exploratory.
- **Batch 2: modality pilots, E15–E30.** Budget proposal ≤ 2,000 model-query-equivalent calls per method per selected modality, ≤ 48 local machine-hours. Only undertake modalities meeting Wave I eligibility. Humans only with separate approved protocol.
- **Batch 3: frozen independent confirmation, E31–E36.** Budget and sample sizes to be derived from pilot variance and predeclared minimum worthwhile effect; freeze once and run once. Requires separate authorization to unseal confirmation data.
- **Batch 4: theory and audit, E37–E40.** Primarily analysis and independent replay; no external holdout retuning.

Budget means *caps*, not targets. Avoid running redundant experiments when existing evidence settles the question. Establish power/precision and minimal worthwhile effect before confirmatory inference. If a method has no honest comparison due to different oracle access, report separate frontiers rather than mislabel an apples-to-oranges comparison as fair.

## 6. Progression without constant check-ins

Within a batch: automatically continue through all preregistered experiments, fix local harness bugs before scoring provided those changes do not affect frozen inference semantics, and perform exploratory follow-ups from development data only. If an experiment fails: classify scientific negative result, invalid manipulation, infrastructure defect, or data infeasibility; preserve evidence and follow the predeclared alternate path. Do not ask about routine defects or null results. Do not change primary metric/holdout/thresholds after confirmation. Material failures that compromise data custody or validity stop affected runs and escalate. No silent per-experiment scope creep.

**Reporting cadence:** one short summary at the end of Batch 0; one substantial scientific report at the end of each subsequently authorized batch. No per-4-minute decision requests. Each report must include full denominator tables, uncertainty, disconfirming evidence, compute cost, source/semantic adjudication failures, replication instructions, and recommendation to proceed/stop/switch modality. Authorization to execute one batch does not imply authorization for subsequent batches or paid costs.

## 7. Outputs

- Frozen experimental registry; provenance and licensing ledger; split and speaker/store-leakage audit.
- Formal specification and independent semantic verification contracts for every intervention.
- Executable harness + reproducibility container, hash manifest, complete run logs.
- Query- and time-normalized discovery curves; blinded review-efficiency estimates.
- Audio and/or receipt independent confirmation report, with negative results.
- Formal existence/infeasibility certificates when tractable.
- Research synthesis, limitations, and claims matrix.

## 8. Current decision required

The owner may approve **Batch 0 only** to start, or approve a **single bounded exploratory block comprising Batches 0–2**, with automatic progression if Wave I and II gates pass and with no paid/human/sealed access. Either choice is consistent with research integrity; neither permits an official confirmatory experiment, external spending or publication. Batch 3 is a separate one-shot confirmation decision.

## 9. Verified external starting points (not sufficient as a full literature survey)

- Google Speech Commands dataset: https://huggingface.co/datasets/google/speech_commands
- ICDAR SROIE tasks: https://rrc-red.cvc.uab.es/?ch=13&com=tasks
- CORD original repository: https://github.com/clovaai/cord
- Formal explanations of neural classifiers: https://ipal.cnrs.fr/formal-explanations-for-ai-systems/
- Perceptual audio adversarial research: https://proceedings.mlr.press/v97/qin19a.html

These sources establish candidate tasks and related methods, not the feasibility or expected success of ReasonForge on those tasks.
