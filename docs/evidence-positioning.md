# What does the evidence actually establish?

13 December 2026 · Research positioning only · [Scientific baseline at 06705f7](scientific-synthesis.md) · [Corrected exploratory record at 7086e39](../campaigns/044/closure.md)

**Finding.** This review found no class of ReasonForge claims that clearly exceeds the expressive power of existing assurance methods used together. In particular, combining formal proofs, empirical observations, explicit assumptions and open objections is already a research area. The most defensible open question is narrower. Can an independent consumer detect exactly which conclusions must be reconsidered when a predicate, model, data source or authorization changes, without having to trust the agent that assembled the argument?

That is a candidate engineering and research problem. No new formalism, implementation or comparative advantage is established here. Decision 044 stays closed. This review uses existing records and public literature only.

## A concrete test of the question

Consider the sentence **“Adding these three margins is a minimal way to make the system extract B incorrectly.”** It contains at least three claims. The recorded output was B. No smaller permitted edit produced B. B was wrong for the intended field. The first two can be evaluated against a complete table. The third needs a reference for the field and a reason to transport it to the edited input.

Let C be the correct clean digit string, A and B different wrong strings, and ⊥ an absent extraction. For [receipt 150](../campaigns/044/report.md), the archived Tesseract-plus-parser outputs give the following answers for mask 7.

|Question about the same mask|Evidence|Disposition|
|---|---|---|
|Did the recorded digit string change?|Clean gave C and mask 7 gave B, with a matching replay digest.|Supported for the archived execution.|
|Is 7 minimal for a nonempty wrong value?|Mask 1 is a proper subset and gave A.|Refuted by one witness.|
|Is 7 minimal for B?|The seven proper subsets gave C, A or ⊥. None gave B.|Supported conditional on the table and domain.|
|Does applying at least those three margins force B?|Mask 15 also includes those margins and gave ⊥.|Refuted.|
|Is B a real transaction error under a plausible physical capture?|The native pixels were preserved and the designated dataset field differs. There is no independent transaction or physical capture record.|Unresolved beyond the dataset task.|

The registered error predicate excludes ⊥. A bare inequality against C would count absence if ⊥ is in the output space. That seemingly small change alters the immediate-deletion evidence. Masks 3 and 6 were absent. Under a predicate counting absence as failure, each would already refute mask 7's minimality. The registered counts remain unchanged. This is a logical reading of the [existing rows](../campaigns/044/evidence/tables.jsonl), not a new campaign result.

## Prior work most likely to make the proposal redundant

The comparison below concerns what the cited approaches can express or check. It does not claim that the tools interoperate out of the box or that their guarantees cover an arbitrary deployment.

|Approach|Existing capability|Boundary exposed by this case|
|---|---|---|
|[Proof-carrying code, Necula](https://homes.cs.washington.edu/~mernst/teaching/6.893/readings/necula-popl97.pdf)|A consumer defines an acceptance policy and checks evidence supplied with an artifact.|An accepted proof concerns the chosen policy and trusted semantics. It cannot choose the intended failure predicate for the consumer.|
|[Program verification in Dafny](https://dafny.org/dafny/VerificationOptimization/VerificationOptimization)|Verification conditions distinguish facts available as assumptions from obligations to establish.|A proof assuming the table is correct does not discharge the obligation to connect that table to the deployed OCR system.|
|[Typed assurance arguments in Agda, Takeyama](https://shonan.nii.ac.jp/archives/seminar/048/wp-content/uploads/sites/26/2014/12/31-Makoto-Takeyama.pdf)|Dependent types can tie evidence to the proposition for which it is offered.|Indexing a proof by predicate and model can reject accidental reuse. An inaccurate annotation can still be supplied through an unverified premise.|
|[SACM](https://www.omg.org/spec/SACM/2.1/PDF) and [Isabelle/SACM](https://link.springer.com/article/10.1007/s00165-021-00537-4)|A structured assurance argument can connect claims, contexts and artifacts. Isabelle/SACM explicitly integrates formal proof and informal justification.|This is the strongest counterexample to the claim that a unified representation is missing. The adequacy of the bridge from a model to reality still requires justification.|
|[Assurance 2.0 defeaters](https://arxiv.org/abs/2405.15800) and [AMLAS](https://www-users.york.ac.uk/~rdh2/papers/AMLASv1.pdf)|Doubts and rebuttals can be recorded. ML assurance can be organized around data, learning, verification and deployment evidence.|Poor clean extraction and unverified capture conditions are objections to extrapolation, even if the finite check succeeds.|
|[Formal XAI duality](https://alexeyignatiev.github.io/assets/pdf/inams-kr21-ea.pdf) and [XChecker](https://link.springer.com/chapter/10.1007/978-3-032-40121-2_6)|Minimal supports and independent validation of explanation implementations are established topics.|A correct explanation of a fixed predicate need not answer a different predicate or establish independent semantic correctness.|
|[W3C PROV-DM](https://www.w3.org/TR/prov-dm/) and [OpenML runs](https://docs.openml.org/concepts/runs/)|Lineage can identify inputs, activities, derivations and responsible parties. Evaluation records can bind a task to a particular implementation and run.|Lineage helps reveal shared sources. Separate files or producers alone cannot establish independent labels, no leakage or representative sampling.|
|[Evidential Tool Bus continuous assurance](https://arxiv.org/abs/2403.01918)|Executable workflows can construct and maintain assurance evidence for changing systems.|Change tracking alone is already covered by prior work. A narrower contribution would need to show better detection of unsound reuse or less unnecessary rechecking.|
|[An Evidence Model for Agentic Processes](https://arxiv.org/abs/2609.08481) and [Auditable Claims about AI Agents](https://arxiv.org/abs/2610.07459)|These preprints directly address claim-specific support, trust assumptions, record coverage and approval scope.|The general idea of separating integrity, completeness, authorization and semantic truth is already articulated. These sources do not establish deployable interoperability.|

## Could existing methods represent the whole case?

**Yes, at the level of a design.** A credible alternative to inventing a new theory would compose the following existing mechanisms.

1. Use a structured assurance case for the top claim, subclaims, scope, objections and unresolved gaps. Make “correct with respect to the dataset” and “correct with respect to the transaction” different nodes.
2. Attach provenance records for the source, annotation, intervention, execution environment, normalizer and extracted result. Declare common ancestors and the authority responsible for each reference. A second rendering implementation checks a different failure mode from a second annotator.
3. Bind a checker's proposition to the exact predicate, absence rule, admissible domain, system version and evidence snapshot. For the finite table require coverage of all necessary rows or a valid smaller counterexample. Keep unverified execution fidelity as an explicit premise.
4. Use a separate evaluation argument for any generalization or behavior-preservation claim. Keep paired sampling, eligible population, comparator, uncertainty and practical threshold attached to the estimate. A statistical interval cannot prove universal preservation.
5. Use a dependency-aware workflow to invalidate or recheck affected conclusions after changes. An agent may retrieve and present the argument. Its interpretation of missing evidence cannot discharge an obligation.

This construction is a paper comparison. It shows a plausible representation path. It supplies neither an implemented integration nor a proof that every interface is sound. The burden now falls on a proposed new method to identify an obligation the composition cannot meet under stated constraints.

## Where reuse can fail

|Change|Evidence that remains useful|Obligation that reopens|
|---|---|---|
|Generic error becomes a specific output B|Complete output table, source and render records|Re-evaluate the predicate and subset claim. Boolean hit flags alone may have discarded the needed output identity.|
|Parser or normalization changes|Original pixels and intervention geometry|Recompute affected field outputs from sufficient retained inputs. An OCR transcript hash cannot reconstruct the transcript.|
|Model is repaired|The old claim as a historical statement and independent references still applicable to unchanged inputs|Establish new decisions or prove suitable equivalence. Reassess explanation validity, gains and regressions separately.|
|Deployment distribution changes|A fixed-domain counterexample that remains admissible|Reassess support, sampling, prevalence and operational relevance.|
|Two sources turn out to derive from one annotation|The recorded values and their agreement|Withdraw the independence inference. Reassess any conclusion requiring independent corroboration.|
|An agent changes the arguments of an approved action|The historical approval for the old arguments|Check the new action against the actual permission scope. Successful execution alone says nothing about authority.|

An original conclusion can remain true for its original scope while being inapplicable to a new one. A sound response distinguishes **refuted**, **unresolved**, **supported under named assumptions**, and **outside the claim's scope**. A missing record is not automatically evidence that an event did not occur.

## Decision standard for novelty

The best candidate problem is **selective reuse of mixed evidence after a change**. Given an existing argument and a revised claim, identify the specific evidence that still applies, expose outstanding assumptions and justify every transferred conclusion to an independent checker. A difficult example is an agent reusing a model certificate after a parser change while its two nominally independent evaluation reports share a source label.

Before proposing experiments, require a written separation from the strongest existing composition.

- **New theoretical capability** would require a precise claim class, a trust model and a justified limitation of existing approaches under the same assumptions. An absent built-in field or an inconvenient integration does not establish inexpressibility.
- **Algorithmic contribution** would require a clearly defined soundness property and a defensible advantage over standard dependency invalidation, proof checking or recomputation. No such advantage is established.
- **Engineering contribution** is credible if the work makes these checks easier to deploy, review or reproduce using existing semantics. That remains an untested proposal.
- **No distinct contribution** is the appropriate conclusion if ordinary assurance cases plus explicit provenance and existing checkers answer the same questions at comparable cost.

Keep [discovery](../results/mechanism/report.md), [certification](../campaigns/044/positioning.md) and [repair](../results/utility/report.md) as separate capabilities. The record supports useful bounded results in each area. It does not support a single end-to-end superiority claim.

### Review limits

This was a targeted public literature review, not a systematic survey or a priority determination. It included primary papers, specifications, project documentation, a presentation on typed assurance cases and recent preprints. No software was evaluated for interoperability. No dataset, protected split or credentials were accessed for the review. The baseline and corrected record remain unchanged. No execution or spending decision follows from this document.
