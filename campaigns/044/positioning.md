# Formal certification of model failures · Positioning and novelty audit

13 December 2026 · [Disposition](closure.md) · [Corrected report](report.md) · [Prior claims audit](../../docs/scientific-synthesis.md)

**Verdict.** The strongest defensible contribution today is a worked example of how an explanation changes with the definition of failure in a real OCR pipeline. The evidence supports an application of established methods. It does not establish a new theorem, a faster algorithm, a first independent explanation checker or a general advantage in discovering failures.

This is a focused review of public literature and archived records. It covers test-case reduction, formal explanations, constraint diagnosis, exact attribution, proof checking and OCR. Priority went to work that could make a ReasonForge claim redundant. This is neither a systematic priority search nor an independent replication. No new study, benchmark or proof-generation exercise was undertaken.

## 1. Which guarantees already exist?

|Proposed claim|Closest prior work and challenge|What survives for ReasonForge|
|---|---|---|
|Removing one edit at a time can miss smaller failures.|Zeller and Hildebrandt explicitly distinguish 1-minimality from eliminating combinations of changes in [Simplifying and Isolating Failure-Inducing Input, §3](https://www.st.cs.uni-saarland.de/publications/files/zeller-tse-2002.pdf). A reducer promising only 1-minimality has met its contract in this example.|A concrete OCR illustration. No new mathematical result or evidence that an existing reducer is incorrect.|
|A minimal set explains a prediction.|[Darwiche and Hirth](https://link.springer.com/article/10.1007/s10849-022-09377-8) connect sufficient reasons, prime implicants and abductive explanations. These fix facts that guarantee a decision across all admitted completions.|A mask that produces a failure is a witness. It does not automatically supply a sufficient reason that forces failure when more switches change.|
|Exact contrastive explanations require a new search algorithm.|[Ignatiev and colleagues](https://alexeyignatiev.github.io/assets/pdf/inams-kr21-ea.pdf) establish minimal hitting-set duality for corresponding abductive and contrastive families. [MARCO](https://markliffiton.com/marco/) enumerates minimal unsatisfiable subsets and minimal correction sets. [Efficient Contrastive Explanations on Demand](https://arxiv.org/abs/2412.18262) addresses listing and smallest contrastive explanations in a distance-based setting.|The full 16-row table is an adequate existing solution for four switches. Any algorithmic novelty claim must beat appropriate enumeration or solver methods under matching semantics.|
|Targeted explanation is new.|The [ViTaX preprint](https://arxiv.org/abs/2604.14209) studies target-class sensitivity and reachability under bounded perturbations. Its robustness query differs from exact equality to a digit string.|Explicitly separating a task-level error from an exact structured output is useful. The broad idea of choosing a target already exists.|
|Exact feature attribution would certify minimality.|[Huang and Marques-Silva](https://arxiv.org/abs/2302.08160) give examples where Shapley importance and formal relevance diverge. Exact arithmetic on a coalition average answers a different question from checking whether any proper subset succeeds.|Attribution may prioritize candidates. A score vector alone does not settle the subset claim. This is no evidence that all attribution methods perform poorly.|
|An independent explanation checker would be unprecedented.|[Towards the Validation of Formal Explainers](https://link.springer.com/chapter/10.1007/978-3-032-40121-2_6) describes XChecker and validation of PyXAI explanations against other implementations. The [related preprint](https://arxiv.org/abs/2511.03169) is related evidence, not a second replication.|Checking a deliberately weaker one-deletion rule is different from uncovering an implementation defect in an explainer promising full minimality. No such defect was established here.|
|Independently checked verification proofs are new.|[Certified LRAT checking](https://arxiv.org/abs/1612.02353) supports SAT proof validation. [A Certified Proof Checker for Deep Neural Network Verification in Imandra](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ITP.2025.1) checks Marabou certificates.|A SAT proof concerns a formula. A neural verification proof concerns an encoded network and property. Neither automatically binds a physical document, OCR runtime, parser and annotation.|
|Sensitivity to white margins is itself novel.|[Tesseract's quality guidance on borders](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html#borders) already warns that borders affect recognition.|The useful record is the predicate-dependent subset pattern, not the discovery that borders matter.|

### Why formal explainers can legitimately use single deletions

Write \(g(S)\) for the exact extracted result with **precisely** the switches in S applied. Let \(F(S)\) be a chosen failure predicate. With a fixed admissible domain D, inclusion-minimality requires a hit and no admissible proper subset that hits.

A different oracle answers \(G(S)=\exists T\in D,\ T\subseteq S:\ F(T)\). It grants permission to use any subset of the available switches. On the full lattice of permission sets, G is monotone even if F is not. For G, checking each one-element removal is sufficient after establishing a hit. Any smaller successful T would be contained in at least one such removal. Minimal permission sets and minimal exact hits coincide under this definition. A call to G may hide an expensive search.

This also explains the constraint encoding. With the desired failure as a hard constraint and the original switch values as soft fixing constraints, releasing a minimal collection of fixes that makes the target feasible corresponds to a minimal correction set. Minimal conflicting sets of fixes block that target. If the target is a particular B, blocking B need not force the original correct output. It can still allow a different wrong value or absence. The relevant duality requires the same admissibility conditions and target throughout. Receipt 150 refutes an inference from exact-mask deletion tests. It does not refute these established monotone-oracle algorithms.

## 2. What exactly happened on receipt 150?

The [archived ledger](evidence/tables.jsonl) stores a SHA-256 digest of the parser's digit string in the `pred` field, distinct from the OCR transcript hash. Read the keys for 150/tess/0 through 150/tess/15. The clean result is C. The empty marker denotes no extraction. A and B are two distinct nonempty digests, both different from C. Their recorded replays agree. Equality is interpreted subject to the usual hash-collision assumption.

|Question|Predicate on \(g(S)\)|Minimal masks for this one receipt|
|---|---|---|
|Any wrong nonempty extraction|\(g(S)\notin\{C,\varnothing\}\)|1, 2, 4, 8|
|The particular wrong result A|\(g(S)=A\)|1, 2, 4, 8|
|The particular wrong result B|\(g(S)=B\)|7, 11, 13, 14|

For mask 7, neighbors 3, 5 and 6 yield absence, C and absence. A singleton such as 1 is sufficient evidence against generic minimality. To certify minimality for B one must exclude B on all seven proper subsets. The saved rows do so. The same distinction holds for the other triples. This reading of existing records is retrospective. **No claim about the overall frequency of target-specific miscertification follows.**

The clearest application-level observation is that changing the question reverses the verdict on the very same edit. Treating absence as a failure would change the predicate again. Also, mask 15 gives absence despite containing each triple. A triple does not force B under arbitrary further edits. Neither the table nor the hash attributes the behavior to a particular internal neural layer. The measured system includes preprocessing, segmentation, recognition and parsing.

## 3. What can be checked independently?

|Claim|Evidence an independent reader would need|Status today|
|---|---|---|
|This particular recorded mask is not minimal.|One admissible proper subset and both recorded outcomes satisfying the exact same predicate.|Available for the four generic claims, conditional on the archived table.|
|This mask is minimal.|Its positive row, all admissible proper-subset outcomes and a check that none are missing, or a sound proof that the proper-subset query is unsatisfiable.|Checkable from the complete four-bit records. The published analysis uses internal code. There is no separate certified checker.|
|This list is complete.|Cover all admissible masks or rule out every additional hit containing no listed minimum. Validate each listed minimum separately.|A reader can check coverage against 16 rows per eligible pair. No guarantee outside those switches and settings.|
|The recorded table reflects actual deployed behavior.|Source and transformation commitments, executable environment, independent rendering, model and parser replay, deterministic ties and numerical semantics.|Some provenance and replay exist. Local raw inputs and the Apple framework are outside the portable record. Output hashes cannot establish faithful execution.|
|The result is wrong in the real task.|Independent target evidence, admissibility and explicit handling of ambiguity and missing outputs.|Dataset-designated digit strings and exact pixel transport only. No independent transaction, listener or physical validation.|

A portable record would bind the predicate including normalization, target and missing-value rules, the intervention universe and order, admissibility, source and rendering hashes, runtime/model/parser identities, and a witness or refutation per obligation. A verifier should reject missing or duplicate masks, mismatched predicates, unsupported encodings and unresolved cases. For a symbolic encoding it would also need a justified link from the encoding to the implementation. Hashes establish integrity relative to a trusted commitment. They cannot vouch for the original data or extraction. A solver timeout stays unknown. This is a gap assessment only. No checker has been built or evaluated under this closure.

## 4. Scaling and the limits of exactness

For n binary interventions and a candidate of size k in an unrestricted black-box table, the costs differ sharply.

|Question|Worst-case evidence or query volume|
|---|---|
|Refute one claimed minimum|One successful proper subset suffices once found. Finding it can require inspecting the final remaining subset.|
|Check an exact candidate exhaustively|Up to \(2^k-1\) proper subsets plus the candidate. For k = 3 this is seven proper subsets, for k = 20 it is 1,048,575.|
|Check a known monotone permission predicate|At most k immediate deletions plus the candidate, counted in oracle calls. Each call can require combinatorial search.|
|Tabulate all interventions|\(2^n\) evaluations per source and model. At n = 4, 16 rows. At n = 30, more than one billion.|
|List every minimum|The output alone can be exponential. If all and only masks of size at least half the variables hit, every smallest such mask must be listed.|

These are worst-case counts for the stated representations. Admissibility, shared subproblems and symbolic structure can lower practical cost. A missing subset in an arbitrary black-box table could hide a success. Conversely a truth-table lookup is cheap when the expensive table was already acquired. Always separate acquisition, proof generation, checking and semantic review. The archived microsecond subset timing excludes the OCR calls and cannot support scalability claims.

## 5. Where exact certification earns its cost

Exactness is warranted when a decision depends on a universal or exclusion claim. It is optional for many ranking tasks.

- **Regression isolation.** A maintainer asserting that no smaller combination reproduces a particular incorrect invoice field needs exact minimality for that field. A short reproducible bug report may only need a witness or a 1-minimal case.
- **Bounded acceptance checks.** A claim that no permitted rendering reaches a specified prohibited output needs an exhaustive or sound symbolic exclusion. A prioritization queue for manual inspection can use approximate scores.
- **Completeness of a diagnostic list.** A reviewer relying on coverage of all minimal intervention sets needs a completeness check under explicit assumptions. A curator seeking representative examples can sample, with coverage uncertainty stated.
- **Training data selection.** A certificate of minimality is insufficient evidence of training benefit. The [prospective utility study](../../results/utility/report.md) and [interaction closure](../../docs/decisions/043-closure.md) already separate those objectives.

No universal legal or regulatory requirement for exact explanations is asserted. The application must justify the quantifier and define the consequences of an incorrect certificate.

## 6. Positioning the 79 families

A common question connects the [existing catalog](../../docs/experiment_catalog.md). **What property of a prediction, intervention or repair does each piece of evidence actually establish?** This is a unifying research framework, not a claim that 79 families establish a single theorem.

|Research strand|Object of study|What transfers across strands|
|---|---|---|
|Discovery and agents|Yield of distinct, independently validated failures at matched cost|A search policy proposes a witness. Coverage and semantic correctness require separate evidence.|
|Formal and probabilistic explanation|Sufficiency, minimality, robustness, weighted reliability and support|Every guarantee names its domain, quantifier, target and uncertainty. A high conditional probability cannot replace universal exclusion.|
|Repair and preservation|Changes in validated correctness and regressions across distributions|A certificate about one model does not automatically survive an update. Improvement needs paired behavioral evidence.|

**Redundancy test.** If a standard exhaustive enumerator plus typed predicates and an ordinary replay log provides the same answer, calling that a new formal algorithm is unwarranted. If established MUS/MCS or explanation checkers provide the same guarantees on an equivalent encoding, the remaining contribution may be integration, usability or an application case. The material reviewed does not establish priority even for the OCR example. A stronger contribution would need evidence of an otherwise unavailable guarantee, a measurable verification advantage under comparable access, or a demonstrable reduction in consequential certification errors. None is established by the present record.

**Disposition.** Retain the receipt as a documented caution about specifying failure predicates. Preserve the negative discovery result and the controlled repair findings separately. No new campaign, confirmation or theory wave is recommended on the basis of this audit alone.
