# Proposed Decision 044 · External discovery

**Design only. No batch authorized.** Baseline `06705f7` stays fixed. Decision 043 is closed. Its predictor, transfer stage and repair experiments remain outside this proposal. The 79 existing families stay intact.

[Owner proposal, unchanged](owner-proposal.md) · [40 experiments](experiments.csv) · [20 competing hypotheses](hypotheses.csv) · [Baseline claims audit](../../docs/scientific-synthesis.md)

The supplied document is a proposal, including its operating instructions and illustrative budgets. The cross-links between experiments and hypotheses, dependencies and operational choices below are suggested refinements. They have no approval or preregistration status. The five public references in the proposal have not been independently checked here.

## Recommended owner decision

If restarting, authorize **one bounded exploratory block covering Batches 0–2**, screening speech and receipts in parallel and advancing each independently. This permits up to 30 registered investigations, including explicit deferrals. Do not require completion of 30 runs when a gate fails. Batch 0 alone remains a narrower option. Neither option opens Waves V or VI.

There is an important feasibility constraint. With no new human review, **verified yield may remain unmeasurable in both modalities**. An original transcript or field label rarely addresses whether a particular transformed clip or receipt remains understandable. Accepting this as a possible stopping outcome protects the question the study is meant to answer.

## Proposed operating rules for the block

|Scope|What a future block could permit|Boundaries and response|
|---|---|---|
|Batch 0 · E01–E06|Review provenance, grouping, two frozen offline models per modality, reversible intervention records, independent reference availability and leakage controls.|Two local engineering days proposed. Review both candidates before allocating later resources. No data transfer permission is implied.|
|Batch 1 · E07–E14|For each passing modality, check formal faithfulness and compare search, ranking, coverage and architecture effects.|At most 1,000 query equivalents per method per modality **across the batch**, 24 aggregate local machine-hours.|
|Batch 2 · E15–E30|Run qualifying speech and receipt branches on development sources only, retaining all unsupported cells.|At most 2,000 query equivalents per method per modality **across the batch**, 48 aggregate local machine-hours. Physical replay, listeners and independent readers require separate permission where applicable.|
|Outside the block|E31–E36 independent confirmation and E37–E40 theory, causal work and final audit.|No access, execution, publication or carryover of unused budget.|

No authority for credentials, network downloads, third-party terms acceptance, cloud work, paid inference, human recruitment, physical replay, official or sealed examples. The repository is offline. A restart would need either approved, already-local source material or an explicit list of permitted acquisitions and terms. Source availability is currently unknown. Other modalities, including camera traps, would need a new scope decision.

### Close the resource gaps before approval

The owner proposal does not specify a Batch 0 inference ceiling, the conversion for backward passes, or a maximum method roster. A concrete conservative option follows.

- Batch 0 would permit 256 source-model evaluations per modality across both architectures, including replay, with no model training. Stop the feasibility screen at the cap and flag inadequate precision.
- Freeze at most six policies per modality across Batches 1 and 2. Charge one source × model × candidate forward per call regardless of batching, including clean calls, retries, additional seeds, restarts and replay. Debit shared tables fully to each beneficiary. For gradient access charge the forward plus at least two equivalents per backward pass, increasing the debit if development timing indicates a higher cost. Report raw forward, backward, verification and solver costs separately. Gradient and score-only methods also need separate access labels.
- Those proposed choices bound the two-modality plan at 512 + 12,000 + 24,000 = 36,512 charged equivalents. This is an accounting upper bound, not projected use. No new budget per experiment, data source, architecture or fallback policy. Count troubleshooting time. Record CPU, accelerator and elapsed times. Stop before an action would exceed either cap.
- A full eight-switch table requires 256 decisions per source-model pair. Two models on just two sources cost 1,024 decisions before replay, exceeding Batch 1's per-method allowance. A four-switch table on 24 sources across two models costs 768 decisions, leaving 232 for verification and other needs. These examples illustrate precision limits. Freeze the domain before scoring, and report insufficient coverage if the remaining budget cannot verify a result. Never treat a pilot as powered confirmation.

## Eligibility and branching

1. **Data custody first.** Use a separate workspace rooted at the baseline commit. Keep the proposal snapshot and record hashes, terms, model provenance, versions and excluded partitions. Require an independent custodian's split manifest without opening protected examples. Group related speakers, recording sessions, merchants, templates, duplicates and derivatives before splitting. An unresolvable link to a protected source quarantines the group. Unknown model-training overlap limits any future generalization claim.
2. **Wave I gate per modality.** Document permitted use, an actual independent reference path for transformed examples, reproducible original-medium errors and a reserved independent holdout. A future intention to find reviewers does not pass E05. Mark missing evidence as blocked. If neither modality qualifies, end with a feasibility report. If only one qualifies, proceed only there. Record the other modality's exclusions without transferring its budget.
3. **Wave II gate per intervention family.** Independently render interventions from their logged specifications and replay decisions. A feature-space flip alone remains a representation result. Preserve mapping failures, unknowns, timeouts and unsupported combinations. Quarantine an unfaithful family from real-discovery claims. Continue another eligible family or modality. Never relax the truth definition to keep a branch alive.
4. **Waves III and IV.** Treat as parallel branches. E20 and E29 may use development-only grouped splits. E21 and E22 remain deferred without separately approved facilities and listeners. E23 requires existing independent labels or a separate reader protocol. E26 remains visibly synthetic. If verification is unavailable, do not substitute a model, metadata, arithmetic or an LLM. Distinguish an unavailable endpoint from an observed zero.
5. **Return once for the block decision.** Record a short feasibility summary, then the mechanism and modality evidence in a consolidated report. Keep going through routine defects and null outcomes within scope. Stop affected work on compromised independence, unsafe data handling, lost ground truth, resource exhaustion or material protocol changes. Preserve the reason, continue unaffected authorized work and report unresolved decisions together. Stop at E30 regardless of results.

## What would distinguish the competing hypotheses?

|Question|Required comparison|Falsifier or limit|
|---|---|---|
|Does formal selection add value beyond edit count?|Identical decision table, one review slot, uniform inclusion-minimal flip versus size-matched random flip, globally shortest flip and opposing margin.|If only the unrestricted random comparison favors minimality, the evidence does not isolate minimality beyond sparsity.|
|Does search find genuinely different failures?|Start from the same data with no shared candidate census. Compare budgeted formal, randomized, margin-guided, task-native quality and gradient-guided policies. Save complete query traces.|A candidate omitted from the final review list may already have been found. Count unqueried witnesses separately from unique source-level wins and reverse losses.|
|Is the representation faithful?|Replay in the original medium, verify the exact target predicate and check every admissible proper subset for any inclusion-minimal claim.|Single deletions in E12 are a diagnostic. For nonmonotone decisions they cannot alone certify inclusion-minimality. A shortest solution requires a complete lower-bound argument.|
|Do edits preserve the task?|Keep search blind to independent evidence. Adjudicate original meaning and transformed interpretability separately. Give method-blind common nominations identical decisions.|A solver-valid flip can be unintelligible, change the field or violate the use envelope. Preserve each failure reason.|
|Does the apparent gain survive operational costs?|Compare yield against model calls, elapsed time and reviewer minutes separately. Report any unequal access to scores, gradients or privileged metadata.|If a lead vanishes with matched access, deduplication or replay cost, narrow the claim. Without reviews, leave human-efficiency estimates unavailable.|

For speech, distinguish the intended command, what a listener can recover from the changed audio alone, and what a device does under physical playback. For receipts, distinguish reference field identity, visible amount and currency, OCR transcription, and field selection. An amount can satisfy an arithmetic check while naming the wrong field. Require independent evidence for each claim. Never infer a physical failure from a digital recording or a natural field error from a synthetic receipt.

### Evidence accounting

For each source and parent, log eligibility, queries, nomination or abstention, exact certificate status, replay, independent semantic decision, realism, duplicate group, review time and final disposition. Preserve invalid, ambiguous, unsupported and unreviewed cases separately. Where review is complete, count distinct verified source failures over all eligible sources at a fixed review budget. Report conditional precision separately. For incomplete adjudication give verified lower and unresolved upper counts and withhold a definitive winner.

Pair methods within source and parent. Resample speaker or merchant groups as intact blocks, preserving related recordings or templates, repeated models and interventions. For crossed store and template leakage, group connected sources together and disclose the number of independent groups. Report fixed-parent estimates when parent replication is insufficient. Do not infer statistical independence from the number of masks.

Before a separate Wave V request, lock the primary contrast, independent adjudication rule, minimum useful difference, power and multiplicity procedure, treatment of uncertainty, split custody and one-shot release process. If either of two endpoints can trigger a success claim, predeclare error control across both. A failed holdout is consumed. No redesign on those examples.

## Status and provenance

The original proposal SHA-256 is `b1156916d870aa236973991e600540b13eac77384aaa4b5d888e99fa673c6adb`. The CSVs index its 40 experiments and 20 hypotheses and preserve the original descriptions. The suggested links are many-to-many and do not declare evidence or outcomes. No E01 provenance work, feasibility screen, implementation, data acquisition, reviewer contact, campaign or holdout access has begun.
