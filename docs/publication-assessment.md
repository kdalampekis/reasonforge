# Publication decision · ReasonForge

13 December 2026 · Assessment of existing evidence only

**Pursue one focused empirical paper on counterexample discovery under a fixed validation budget.** Keep neural repair as a separate result. Close work on a new evidence-reuse checker. Defer an applied system because the external study found no nomination advantage and both receipt pipelines often failed on clean inputs.

This is a recommendation for scientific writing. It authorizes no submission, publication, new experiment, spending or external release. The decision uses the archived evidence and earlier reviews. It makes no claim of priority.

## The paper worth drafting

**Working title** — *Does inclusion-minimality improve counterexample discovery beyond edit size? A controlled study of neural classifiers with nuisance features*

**Falsifiable question.** Given identical access to model decisions and one semantic validation per eligible source, does sampling an inclusion-minimal prediction flip yield more source-preserving failures in expectation than sampling a prediction flip matched for edit size?

**Primary claim.** On the fixed 14-bit majority-nuisance task, with the prespecified deeper ReLU architecture and radius-three edit domain, the inclusion-minimal rule increased expected validated yield by **2.37 failures per 16 validation slots** over the size-matched rule. The 95% paired seed interval was 2.03 to 2.72. The Holm-adjusted sign-flip p value was 0.00000381. The original architecture showed the same direction, +1.88 [1.60, 2.15], as a secondary comparison. [Protocol](decisions/039-mechanism.md) · [Paired estimates](../results/mechanism/paired.csv)

**Why it is informative.** Both rules saw the same 469 nonidentity candidate edits per anchor. The control matched the distribution of edited-bit counts *within each anchor*. Any difference in expected yield therefore survives an explicit control for sparsity. The tested rule still changes which coordinates and margins are selected. The comparison cannot assign an incremental effect to having a proof certificate in hand.

**What a reader should see first.** Show expected paired differences by training seed, then realized counts. The deep policies yielded 56 versus 8 hits in 320 slots each. The original policies yielded 68 versus 23. Expected differences favored minimality on every seed in both architectures. The realized draws favored it on 19 of 20 deep seeds and 17 of 20 original seeds. Use the 20 paired seed blocks per architecture for uncertainty. The 320 slots share sources and parents. [Anchor records](../results/mechanism/anchors.csv) · [Study report](../results/mechanism/report.md)

**Strongest objection.** The synthetic label rule may make some types of sparse coordinate changes especially likely to preserve the source. All seed blocks share the task and source split. They establish sensitivity to training randomness on one problem. They cannot establish robustness to a different task. Matching edit size does not match edit identity. The study supports discovery yield per validation slot, with no claim of lower wall time, fewer model calls, superiority to a semantics-aware oracle or a new formal algorithm.

**Boundary evidence.** Include the [corrected external result](../campaigns/044/report.md) prominently. All six receipt nomination rules reached the same eight affected source–pipeline pairs. The comparison saturated and clean accuracy was weak. This rules out using the study as positive evidence for external superiority. It also leaves general equivalence unsettled. Use a short limitations section for this result, without pooling benchmarks or converting the certification example into a discovery win.

## Why discovery ranks ahead of repair

|Criterion|Discovery|Repair and preservation|
|---|---|---|
|Precise question|Does minimality add yield beyond edit size?|Does preserving logits reduce enough regressions to improve reversed accuracy on the same repair pool?|
|Strongest controls|Same anchors, complete local candidate access, identical edit-size distributions, one validation slot and independent source checks.|Same parent, verified examples, replay draws, optimizer and updates. Continuation, mean loss, full preservation, common offset and half-margin arms.|
|Evidence strength|Large, consistent expected contrast. The primary comparator directly tests the central alternative explanation of sparsity.|Strong objective controls and exact correction accounting. Smaller primary gain, opposite direction on the other architecture.|
|Reproducibility|The primary comparison can be inspected from anchor and paired tables. Reproducing candidate validity requires the parent execution and subset audit.|Branch tables expose aggregate effects. Regenerating them additionally requires fitting multiple branches and reconstructing the common evaluation slice.|
|Remaining burden|A bounded benchmark claim can be drafted from existing results. A portable replay package and an independent check are outstanding.|A descriptive architecture-dependent tradeoff can be written now. A recommendation about when to apply preservation would need a prospectively tested decision rule or further independent evidence.|
|Disposition|Lead paper candidate.|Preserve as a separate empirical finding. Defer a standalone method claim.|

The preservation result deserves a distinct question because the controlled comparison intervenes on the loss after the examples have been chosen. On the deeper networks full preservation added **1.02 reversed-accuracy points [0.16, 2.02]** over identical error replay, positive on 14/20 seeds, Holm-adjusted p = 0.0410. It prevented 21.20 regressions and gave up 12.85 corrections per seed on 816 assignments. On original networks the corresponding change was **−0.61 points [−1.19, −0.12]**. Opposite signs alone do not establish a causal effect of depth. The larger +7.65-point deep gain from verified replay over continuation added supervision and loss weight. It cannot be attributed to preservation or the discovery rule. [Branch evidence](../results/mechanism/branches.csv) · [Accounting](../results/mechanism/report.md)

## Readiness and stop rule

1. **Preserve the original statistical family.** Discovery and preservation were the two primary deeper-network comparisons. Retain the original Holm adjustment and disclose both outcomes, even if the manuscript focuses on discovery. Report seed sign exchangeability as an assumption. Keep historical five-seed work, matched-set repair, post-inspection singleton analyses and external pilots labeled separately.
2. **Separate auditability from replication.** The repository contains the protocol, row-level summaries, implementation and hashes. The original internal audit used a second deployed evaluator. The [documented reproduction path](mechanism-reproduction.md) also calls for prior local artifacts, and the [audit script](../scripts/mechanism_audit.py) reads historical runs. A clean-room reproduction by an independent party is undocumented. Do not describe the result as independently replicated.
3. **Minimum remaining work for the bounded claim.** No new scientific experiment is necessary to draft it. Before submission, isolate the fresh-study reconstruction from historical dependencies, document how to recreate the exact statistic and verify the package independently. That check has not been authorized or performed here. Availability of a useful empirical contribution does not by itself establish publication novelty or venue fit.
4. **Decline scope inflation.** If the intended paper requires a novel algorithm or a realistic discovery advantage, archive the manuscript in its present form. Do not substitute receipt certification, neural repair or an assurance architecture for the missing evidence.

## Closed and retained questions

The [evidence-reuse assessment](change-aware-evidence.md) closes the checker proposal. Missing provenance can make histories indistinguishable. Semantic reuse is possible under explicit transfer assumptions. The minimum-cost certificate abstraction concerns realized outcomes and leaves acquisition planning under uncertainty distinct. Retain that question without implementation. Preserve [formal certification](../campaigns/044/positioning.md) as a worked application. The current 79-family record remains intact.
