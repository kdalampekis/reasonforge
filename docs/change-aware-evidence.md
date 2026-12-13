# What must be rechecked after a change?

13 December 2026 · Theoretical decision note · [Previous positioning](evidence-positioning.md) · [Corrected receipt record](../campaigns/044/report.md)

**Decision. No new checker is justified by the current examples.** Two conclusions can be defended. First, recorded reachability alone cannot decide whether evidence transfers when material dependencies may be missing. In some cases no checker with the same observations can decide. Second, given the missing information or a suitable transfer proof, an existing incremental assurance workflow can express every reuse decision worked through below. A new algorithm would need a stronger separation.

This is a paper comparison. All change scenarios are hypothetical except the previously recorded receipt values. No tools were benchmarked, no assurance framework was implemented and no new model outcome was collected.

## 1. A question with a definite answer

Given a fixed claim, a specified change, a trusted record and a priced menu of possible checks, **which checks would suffice to support the updated claim, and when is that impossible?**

“Smallest” needs a unit. Retaining a tiny subset of evidence can increase recomputation. One expensive external adjudication can cost more than several local proof checks. Measure reconsideration by the cost of distinct new checks, including validation of any transfer evidence. Report evidence retained separately. Distinguish a sufficient set of successful checks from a strategy that learns their outcomes as it runs.

### Objects and trust boundary

Let \(E\) be immutable historical records. Describe each record by the proposition it supports, artifact versions, scope, producing process, assumptions and known lineage. Bind the new claim \(C_1\) to a model and parser, input domain, intervention semantics, failure predicate including absence, reference authority, environment and quantifier as applicable. A change \(\Delta\) can also change which assumptions the consumer is willing to accept.

Let \(K\) consist of authenticated observations, the recorded changes, explicitly accepted assumptions and checked rules about the relevant systems. Let \(\Omega(K,\Delta)\) be the nonempty set of complete histories consistent with that information, including possible omitted dependencies. The old system and the new system can both appear in one history. An unrecorded edge is unknown unless a trusted completeness statement rules it out. The actual history must be among the possibilities for a real-world guarantee. An empty set signals inconsistent evidence and blocks acceptance.

For each reusable item \(e\), distinguish the historical assertion \(H_e\) from the proposed current assertion \(P_e\). A checked bridge might establish \(H_e\land B_e\Rightarrow P_e\), where \(B_e\) states, for example, equal deployed predictions on a specified finite set. A dependency edge is neither this implication nor proof of its premises.

|Question|Example of an adequate obligation|What alone does not discharge it|
|---|---|---|
|Logical validity|Show that the new assumptions imply every premise used by the old derivation and that its conclusion implies the new proposition, possibly through a checked translation.|Similar wording, or a successful proof about the old model.|
|Empirical applicability|Bind the observations to the target population, sampling design, measurement process and model. For a finite distribution change, verify support, weights and invariance of the relevant conditional outcomes.|An unchanged data file, or a confidence interval from a different population.|
|Evidence independence|Specify the required property. For source separation, show disjoint relevant origins under sufficiently complete lineage. For probabilistic independence, justify the probabilistic assumption separately.|Distinct report IDs, distinct signers or even disjoint origin IDs by themselves.|

An empirical assertion must say what the procedure established. For example, “the recorded sample accuracy is 0.90” can be exact. A valid confidence procedure does not turn a realized interval into a deductive guarantee that the deployment parameter lies inside it.

### Output contract

A candidate answer contains retained support \(E'\subseteq E\), proposed checks \(O_\Delta\), explicit residual assumptions and a derivation for \(C_1\). A pending obligation is a question, not a premise. Let \(D\) contain only authenticated *results* of completed checks, negative results included. Use the updated histories \(\Omega_D\) consistent with those results. Acceptance requires

\[
\Omega_D\ne\varnothing,\qquad
\forall w\in\Omega_D:\quad
\left(\bigwedge_{e\in E'}P_e(w)\right)\land C_1(w).
\]

The derivation must expose how the current propositions and accepted context support the claim. Include any extra facts used in that context explicitly. Old records can remain available even if they cannot serve as current premises.

Return **supported under named assumptions** only after checking the derivation. Return **refuted** on checked evidence establishing the negation, **unverified** for an unresolved alternative, timeout or missing premise, and **inconsistent** for contradictory trusted records. Failure of one route to a claim does not refute the claim. If a check reveals that a trusted premise was wrong, suspend dependent conclusions and revise the trust base before proceeding.

## 2. Three approaches on identical inputs

The comparison uses one evidence snapshot, check menu, costs, trust policy and target. Full re-verification regenerates or rechecks every relevant item and can still fail on a missing external fact. The incremental comparator has versioned dependencies, typed claim nodes, validation tools, conditional propagation and explicit unknowns. It may invoke the same semantic checks as the candidate. The proposed semantic approach is the output contract above, not software. Its table entries describe sufficient obligations, without claiming optimality.

|Change and claim|Full re-verification|Existing incremental assurance, configured for this claim|Candidate semantic reuse|Finding|
|---|---|---|---|---|
|Model M becomes M′. Preserve a finite evaluation score on fixed labeled rows.|Execute M′ on every row and check references and score.|Retain references. Validate a supplied prediction-equivalence certificate for these rows or refresh affected decisions and score.|Reuse the score if row-level equivalence and the same labels, weights and scoring rule are established. Otherwise recompute what is missing.|Same transfer opportunity. An equivalence proof may cost more than replay.|
|Failure target changes from any wrong value to B on receipt 150.|Revalidate all outputs and recompute minimality.|Keep the complete output table. Invalidate the predicate-dependent verdict and evaluate the new predicate.|For mask 7 inspect its output and seven proper subsets. No OCR call if the trusted table is sufficient.|Both reuse the table. The old generic flags alone are insufficient.|
|An annotation is corrected on one row. Claim concerns evaluation accuracy.|Rebuild predictions and score against revised labels.|If labels never entered inference, retain predictions. Re-score that row and update any dependent eligibility or aggregation.|Same. Prove label-blind inference and fixed eligibility before using a one-row correction.|A missing label-to-preprocessing link can defeat both.|
|Deployment weights change on known strata. Claim concerns the new weighted score.|Re-establish all stratum scores and weights.|Keep current stratum scores if their conditional meaning is unchanged. Recalculate the aggregate.|Same. Require support and unchanged conditional scores or new evidence for changed strata.|Both must abstain on unsupported strata unless valid bounds suffice.|
|An agent changes an approved action's amount. Claim concerns authorization.|Recheck action, policy, authority, expiry and context.|Re-evaluate the policy against the new arguments. Reuse unchanged identity evidence with valid scope.|Same. A signed exact-argument approval cannot authorize a changed amount. A valid bounded delegation may.|Policy scope settles reuse, not the mere fact of a change.|
|Two corroborating reports acquire a possible shared origin.|Recheck both origin chains. Rerunning report generation cannot establish source separation.|Open an independence objection. Require completeness or a verified source-separation attestation.|Same. Preserve the observations and suspend the corroboration inference.|Neither can resolve hidden ancestry from identical visible records.|

**Selectivity criterion.** On the same information, both methods must support the same scoped claim soundly. The candidate must avoid an actual check required by the comparator after counting bridge verification, extra metadata, prior certification and any trusted external services. Abstaining more often or being given a better provenance record is not a selectivity improvement. The table supplies no strict advantage over the configured incremental comparator.

**A limited separation from a specific maintenance rule.** Suppose a single verification goal directly consumes a whole model artifact and proves accuracy on a fixed ordered panel. A new model package changes one parameter in a branch proved unreachable for this panel. The direct-goal rerun policy described in the [ETB example, Figure 7](https://arxiv.org/pdf/2403.01918) would rerun that goal if it is modeled as one directly affected node. Given the same trusted proof of unreachability, an authenticated diff confined to that branch, identical execution semantics and unchanged labels, replay of the panel is unnecessary. If checking the diff and proof costs one unit and the monolithic rerun costs ten, nine units are avoidable. These are stipulated costs. An ETB workflow exposing the transfer check separately could also realize this saving. The limitation belongs to the specified granularity and rerun rule, not to ETB as a framework.

## 3. Worked cases

### A. A change in predicate can reverse minimality with zero new inference

In the [archived ledger](../campaigns/044/evidence/tables.jsonl), mask 7 yielded B. Its immediate subsets 3, 5 and 6 yielded absence, the correct string and absence. Singletons 1, 2 and 4 yielded a different wrong string A. The empty mask yielded the correct string.

One singleton refutes generic nonempty-error minimality. The complete eight-row restriction establishes B-specific minimality conditional on the recorded outputs. Mask **7 itself** supplies no proof of minimality. A table reduced to Boolean wrong-value flags would look identical if singleton 1 had instead produced B. In that possible history B-specific minimality is false. Thus the retained representation affects the answer even when the dependency graph is unchanged. This is a reason to retain predicate-relevant outputs, not a reason to re-run every model.

### B. A distribution change can leave a claim supported, unresolved or refuted

Suppose a fixed finite task has exact stratum accuracies 0.9 and 0.6. Under weights (0.5, 0.5) accuracy is 0.75. Under (0.2, 0.8) it is 0.66 if the conditional distributions and pipeline remain fixed. Reweighting needs no fresh predictions. Retaining only the original aggregate would be insufficient.

Now place 0.1 mass on an unobserved stratum and scale the previous weights to (0.18, 0.72). Accuracy is \(0.594+0.1u\), where \(0\le u\le1\). The claim “at least 0.59” follows immediately. “At least 0.65” requires \(u\ge0.56\). An authoritative lower bound of 0.60 suffices without an exact new score. If no such evidence is obtainable, that claim stays unverified. “At least 0.70” is refuted by the upper bound 0.694.

These are arithmetic examples with exact conditional values. Replacing them with sample estimates would introduce sampling and transport obligations. A conventional workflow can invoke the same bound calculation.

### C. An omitted dependency creates a hard information limit

A claim requires two independently sourced annotations, defined here as different ultimate origins. A change replaces the provider behind report R₂. The visible graph shows R₁ from provider A and R₂ from provider B. Both reports agree. In history \(w_a\), B uses a fresh source. In \(w_b\), B silently copies A. Visible reports, signatures, change log and recorded edges coincide.

The source-separation claim holds in \(w_a\) and fails in \(w_b\). Any checker restricted to that observation must give the same answer in both. Accepting is unsound in \(w_b\). Refuting is unsound in \(w_a\). **Unverified is the only sound definite disposition available for that information state** if the checker must return a status and the records are consistent. Rechecking signatures leaves the histories indistinguishable.

This demonstrates a limitation of recorded dependency information. It applies equally to the proposed checker. Obtaining a trustworthy origin record changes the information state. Treating the new information as an algorithmic victory would confound access with reasoning.

## 4. Candidate soundness statement

**Proposition, conditional reuse.** Assume the actual history belongs to the initial nonempty completion set. Each accepted check result is truthful within its stated scope, including declared completeness of any lineage it relies on. Any excluded dependency is excluded by a justified constraint or is explicitly outside the conditional guarantee. The checker binds every proof and observation to its exact subject, version, domain and predicate. For each retained current premise it checks a sound derivation from the trusted context, historical facts and discharged results. Every inference rule preserves truth in all surviving histories. The finite derivation is well founded and uses no unresolved assumption as an established fact. Then every supported conclusion holds in the actual history under the named assumptions.

**Argument.** Truthful results retain the actual history. Each leaf is therefore true there. Checked transfer bridges establish the current premises in every surviving history. By induction in dependency order, every derived node is true in every surviving history, including the conclusion. An inconsistent context cannot serve as a proof. The argument guarantees neither completeness of the checker nor correctness of an untrusted observation or the adequacy of the chosen real-world model.

This is a standard soundness argument, not a novel theorem. The impossibility in case C explains why a trustworthy bound on missing dependencies or explicit abstention is necessary. A graph-only rule that preserves every node with no recorded path from the change is unsafe under arbitrary omissions. A rule that discards everything is safe from that particular mistake but loses reusable historical facts.

## 5. What is the smallest set?

For a **finite**, nonempty collection of possible histories, fix a menu J of deterministic, trustworthy checks, a fixed realized history \(w_*\) where the desired claim holds, and additive nonnegative costs \(c_j\). Let B be the histories where the claim fails. Each check j excludes

\[
X_j=\{w\in B:q_j(w)\ne q_j(w_*)\}.
\]

A minimum-cost *certificate for those realized results* solves

\[
\min_{S\subseteq J}\sum_{j\in S}c_j
\quad\text{subject to}\quad\bigcup_{j\in S} X_j=B.
\]

**Why this is exact for that abstraction.** If a bad history remains uncovered, it agrees on every selected result and still prevents support. If all are covered, every surviving history satisfies the claim. For a fixed retained evidence bundle requiring its own validity, include violations of those premises in B. If the consumer also requires proof objects, include their checking obligations and costs. The abstraction assumes the consumer can establish coverage. It does not provide such proofs for free.

Example with bad histories arising from a model mismatch, a stale label or a shared source. A joint manifest check costing 3 rules out the first two. Two separate checks cost 2 each. An origin check costing 2 is the only way to exclude the third. The least cost is 5, with two checks. The three separate checks cost 6 and are also inclusion-minimal. Without the origin check no set suffices. If the current record already excludes every bad history, the empty set suffices.

The optimization is weighted set cover in this model. Conversely any finite set-cover instance can be encoded by one good history, one bad history per element, and a binary check per set that differs from the good history exactly on its members. General exact optimization therefore inherits set cover's hardness. This does not imply that every restricted case is difficult.

The realized results are unknown before checking. **A cheapest certificate after the fact is not a cheapest plan before the fact.** A fixed nonadaptive plan that must decide truth for every history must separate every good–bad pair, rather than one good history from all bad ones. An adaptive strategy additionally needs an objective such as expected or worst-case cost and a policy for unavailable checks. No distribution over check outcomes is assumed here. [Golovin, Krause and Ray](https://proceedings.neurips.cc/paper/2010/hash/1e6e0a04d20f50967c64dac2d639a577-Abstract.html) study adaptive equivalence-class determination with a Bayesian objective. That line of work is a direct comparator for any later claim about choosing checks sequentially.

## 6. Prior-work challenge and disposition

The following narrow comparison checks for redundancy. It distinguishes published capabilities from the hypothetical configuration used in the scenario table.

- [ACCESS, especially the ACME traceability and validation facilities](https://eprints.whiterose.ac.uk/id/eprint/211554/8/1-s2.0-S0164121224000773-main.pdf) supports fine-grained artifact links, validation programs and connections to Isabelle. [Jaradat and Graydon](https://www.cs.york.ac.uk/rts/static/papers/R%3AJaradat%3A2014.pdf) describe versioned evidence and input manifests. An artifact-level reachability baseline would undersell this work.
- [Incremental abstraction-carrying code, §5](https://cliplab.org/papers/inc-acc-lpar06.pdf) rechecks direct and propagated effects using dependency structures and incremental certificates. [SMT-based summary repair](https://link.springer.com/article/10.1007/s10703-023-00423-0) addresses semantic reuse across program versions. Checking a bridge instead of rerunning unchanged work is familiar within defined verification domains.
- [Evidential Tool Bus, §3 and Figure 7](https://arxiv.org/pdf/2403.01918) distinguishes direct reruns from indirect work that can be skipped when regenerated evidence does not change. Workflow specification and validation still require human input. This is not a universal minimum-cost guarantee. [Assurance 2.0](https://arxiv.org/abs/2405.15800) already represents objections and unresolved doubts.
- [Libkin on certain answers under incomplete information](https://homepages.inf.ed.ac.uk/libkin/papers/ijcai15.pdf) describes possible-world reasoning and cautions about naive intersection semantics. Here the query is a closed Boolean proposition over an explicitly specified set of histories. Translating that idea to evidence is not itself a new inference principle.

**Verdict.** There is a demonstrable information limit for impact decisions made from incomplete records, and a strict improvement over indiscriminate invalidation when sufficient semantic evidence is available. Neither result separates a new checker from existing methods given the same evidence. The cited work supports the ingredients. This review has not verified a single implementation covering every heterogeneous case, and absence of such an implementation would establish at most an integration question.

Stop the novelty claim here. Reopen it only with a precisely restricted incumbent method, identical observable information, a specific claim it cannot justify soundly and a demonstrable way to discharge that claim without introducing stronger assumptions. Discovery, certification and repair remain separate. No implementation, experimental campaign, Wave V or VI activity, paid call or protected-data access is proposed.
