# What explains a learner's inability to fit its observations?

**ReasonForge · LR-16 · 14 December 2026**

A classifier can fit every observed label even when a symbolic family cannot. We found this mismatch in **380 of 900** archived LR-15 histories. The discrepancy motivates explaining rejection of the family itself.

**Primary result.** On 40 distinct new targets, networks taught from a grammar selected using every minimal conflict had 10.31% held-out error. Prediction-distance selection gave 14.22%. The paired difference was −3.91 percentage points (95% interval −6.88 to −0.94). The registered policy comparison passed.

![Student error by target family and supervision](transfer.png)

**Two cautions change the interpretation.** The conflict policy chose a new sensor on 13 tasks versus zero for distance. Corrupting one of 16 labels per task reversed the sign of the observed difference. A probabilistic comparator also gave better symbolic predictions. This study establishes neither an information-matched neural gain nor a general advantage over structural search.

The logical correspondence is an application of existing theory. The contribution under examination is the empirical value of choosing a change to a learner based on its conflicts.

## 1 · LR-15 audit before the new work

The archived closed forecaster assigned zero probability to 383 actual answers. Its empirical negative log likelihood is **infinite**. The reported 1.857 bits used a floor of 10⁻⁹ on the observed outcome probability. This is a clipped scoring convention, distinct from a smoothed forecast.

We evaluated the mixture p′ = (1 − α)p + α/2 on the same 9,000 query histories. No acquisition was rerun. These measurements compare predictions at the questions actually asked. They do not compare different sets of queries that alternative policies might choose.

|Forecast|Log loss in bits|Brier score|
|---|---:|---:|
|Closed, clipped for log score|1.857|0.1766|
|α = 0.01|0.899|0.1758|
|α = 0.05|0.794|0.1731|
|α = 0.10|0.755|0.1704|
|α = 0.20|0.730|0.1672|
|α = 0.40|0.746|0.1699|
|Open mixture|0.580|0.1271|

Smoothing explains much of the numerical gap. The open mixture still improved over the best displayed grid value. Averaging within each of 76 distinct truth tables before paired resampling gave −0.164 bits (95% interval −0.233 to −0.095). This retrospective grid is exploratory. The remaining difference bundles a larger grammar with adaptive weighting.

**Dependence.** The 100 tasks contained 57 distinct outside targets and 19 inside. With equal weight per outside table, hybrid rejection versus closed entropy gained 14.91 pp (3.80 to 26.61), versus low-error committee lost 11.99 pp (−21.64 to −2.63), and versus open entropy lost 16.96 pp (−26.32 to −8.48). Hybrid output error versus full retraining changed by −3.11 pp (−4.99 to −1.33). Related templates still share structure.

## 2 · E01 · Changing the classifier being explained

Fix a nonempty finite family H and indexed observations. Let E(h) be the indices where h disagrees with the observed labels. Write S for the selected indices. The family is rejected exactly when S intersects every E(h). Equivalently, B is the conjunction over h of disjunctions of the selectors indexed by E(h). An empty clause means a fully consistent hypothesis exists.

**Sufficient reasons.** B is monotone increasing. At the all-selected positive instance a term fixes some selectors on. Its weakest completion sets the others off. It implies rejection exactly when that weakest completion rejects. Prime terms are therefore precisely inclusion-minimal inconsistent observation sets relative to H held as hard background. The disjunction of these terms equals B by finite deletion. Since all literals agree with the all-selected instance and B is monotone, B itself is its complete reason there.

**Necessary reasons.** Deleting indices C restores consistency iff E(h) is contained in C for some h. The minimal correction subsets are exactly the distinct inclusion-minimal E(h). A positive clause on C is entailed by B iff selecting everything outside C fails to reject. Thus the prime clauses correspond to these minimal deletion sets. They are minimal hitting sets of the conflicts. A necessary clause can be disjunctive. It does not make every member individually necessary. The archive retains every compatible hypothesis index after each minimal deletion.

**Boundary cases.** If all observations are consistent, there is no positive conflict and the empty deletion suffices. We do not describe the constant-false predicate as the positive complete reason of that negative instance. Minimum cardinality is stricter than inclusion minimality. A deletion is a consistency operation, never evidence that the deleted label was incorrect.

In the supplied XOR example, E(A) = {1,3}, E(B) = {1,2}, E(A ∨ B) = {1}. Both the unique minimal conflict and the unique minimal deletion are {1}. Even all three observations cannot distinguish XOR from NAND. The fourth input 00 can.

## 3 · Exhaustive checks and dual diagnosis

Each of 100 archived parents has nine final acquisition histories with 16 labeled observations. For every history we evaluated all 65,536 selector masks by a subset-sum transform over the mismatch histogram. We independently enumerated both frontiers with MARCO. Its Z3 map solver blocks supersets of a shrunk conflict and subsets of a grown satisfiable set. The consistency oracle checks the explicit family. A separate Z3 bit-vector query searched for a selector distinguishing the 100-clause formula, the conflict DNF or the minimal-deletion CNF. All 900 queries returned unsatisfiable.

**Counts.** 58,982,400 selector assignments, 12,198 minimal conflicts, 3,451 minimum-size ties across the rejected histories and 4,096 nonempty minimal deletion sets. There are 391 additional empty deletions for consistent histories. The shortest conflicts had sizes 2, 3, 4, 5, 6, 7 and 8 on respectively 270, 27, 180, 27, 3, 1 and 1 histories. These are repeated observations on shared parents.

**E04 · Same evidence, two objects.** We independently extracted maximal monochromatic cubes of each final neural decision and checked for any disclosed counterexample under the same 16 observations. The hidden feature was still unavailable to these networks. Correct means exact agreement on disclosed inputs only.

|Neural decision|Family compatible|Family rejected|
|---|---:|---:|
|All labels fit|387|380|
|One or more mistakes|4|129|

Among the 62 rejected hybrid histories from LR-15, 49 neural classifiers fit all observations. This explains why a policy requiring an observed neural error often lacked a trigger. No inference about unobserved labels follows. The persisted record contains the actual observation IDs, both prime representations, smallest conflicts, minimal deletion hypotheses, neural primes and contradicted neural terms.

## 4 · E02 · What a conflict cannot identify

Two identical visible inputs labeled zero and one form a two-row conflict for every deterministic learner restricted to that input. The same record can arise from a missing bit, a lossy encoder, a flipped label, or a stochastic target with two different outcomes. We instantiated all four worlds. Each gave the same conflict and the same two singleton deletions. Any deterministic diagnosis using just that record must return the same answer for all four. Additional evidence is necessary to identify the cause.

Separate finite examples in examples.csv show when a larger term budget, a wider interaction or XOR restores consistency among the tested repairs. Capacity here means symbolic term count. We cannot infer the required neural width or prove the physical source of a label error.

**Operational ambiguity.** We tested four competing extensions on the hybrid histories and counted exact fits. On the 62 rejected cases, ten contained visible collisions and 28 violated monotonicity, including collisions. Exactly one extension fit on 57 histories and two fit on five. A unique fit within this menu is not a uniquely identified real-world cause.

|Data|Rejected|No extension fits|Exactly one|Multiple|
|---|---:|---:|---:|---:|
|LR-15 hybrid|62|0|57|5|
|New clean|27|0|26|1|
|One corrupted label|35|30|5|0|

The audit checks all alternatives, including the sensor's actual values. This is privileged diagnostic evidence, never an input to the rankers. Under corruption, 30/35 rejections resist all four repairs. A system that must always recommend an expansion would overstate what the observations establish. A safe operational output here is unresolved, followed by a request for independent evidence.

## 5 · E03 · Choosing an extension

The starting grammar has 100 functions. Extensions allow a third term (335), a third literal per term (245), an XOR mechanism (140), or a sixth bit with the original logical budget (201). Each contains the starting family. Rankers cannot read the new sensor. They marginalize each latent value with equal probability. An acquired sensor supplies real values only after selection, with a separate all-extension audit for evaluation.

For a conflict, ask whether some member of a proposed extension can satisfy that conflict alone. The all-MUS score averages these binary outcomes. Its input is the complete reason in prime DNF. A separate complete-reason row would duplicate it. Single uses the smallest conflict, then smallest mask. The hybrid also rewards low normalized prediction distance. The probabilistic comparator averages a likelihood with 10% label error over each grammar. The fixed and size orders need no evidence.

|First choice|LR-15 fits /62|New clean fits /27|Clean symbolic error, all 40|Corrupt fits /35|
|---|---:|---:|---:|---:|
|Fixed order|16|6|18.75%|1|
|Smallest family|20|10|14.38%|1|
|Prediction distance|36|14|14.22%|3|
|Single MUS|26|12|13.59%|1|
|All MUS|33|17|10.31%|2|
|Probabilistic|57|27|7.34%|5|
|Neural + MUS|54|24|9.22%|5|

Different members can resolve different conflicts. Even resolving each conflict separately does not imply one member satisfies all observations. The probabilistic score evaluates joint compatibility more directly. The all-MUS order required a mean 1.48 extensions to a fit on clean rejections, versus 1.81 for distance and 1.00 for probability. These are simulated prefix costs after ranking, not measured solver accelerations. All methods choose the minimum empirical error member within the selected family, breaking ties by pool distance.

## 6 · E05 · Transfer, preservation and supervision noise

We selected 40 new truth tables disjoint from LR-15, ten per extension. Each task has 16 observed labels, 32 further unlabeled pool inputs and 16 reserved inputs. No additional target labels were purchased. Train a visible tanh parent for 80 Adam updates. If H₀ survives, keep it. Otherwise choose one extension. Distill its specification on the 48-input pool to a fresh student for 80 updates, matched across the two policies. The corrupted arm flips one observed label and retains clean evaluation.

|Condition|Parent error|Distance student|All-MUS student|Difference in pp|
|---|---:|---:|---:|---:|
|Clean|22.03%|14.22%|10.31%|−3.91|
|Corrupted|26.25%|16.41%|18.59%|+2.19|

The paired analysis resampled tasks within each of four strata 10,000 times. On clean data, all-MUS won 12, tied 21 and lost seven. The noise interval was −0.31 to +4.84 pp. This observed reversal is uncertain. Of 499 correct original reserved predictions, all-MUS lost 25 versus 21 for distance. With corruption the losses were 49 versus 28 of 472. Aggregate gains can coexist with regressions.

**Unequal sensor cost.** Clean all-MUS selected the sensor 13 times, distance zero. This means 208 observed feature values plus sensor access for 32 unlabeled teaching rows per affected task and continued access at inference. No new class labels does not mean equal information.

In a post-hoc symbolic analysis denying both methods sensor access, errors were 12.50% vs 14.22%. Giving both the sensor exactly on visible collisions yielded 8.44% vs 10.47%. These are reranked teacher scores only. Students were not retrained on those alternatives. A causal attribution to complete reasons at matched information cost remains unestablished.

## 7 · Scientific interpretation

The most defensible finding is the mismatch between a classifier's ability to fit observations and the adequacy of a symbolic family. Both can be tested exactly on a stated domain. The rejection proof can guide a choice, but it does not identify the cause or prescribe a unique repair.

The clean student comparison passed against distance as a **policy**. Its advantage concentrated in sensor and XOR tasks and did not persist with corrupted supervision. Probabilistic ranking was stronger in the symbolic comparison. No probabilistic student was part of the registered primary experiment. The new tasks are distinct tables drawn from related extension templates. This is not evidence on independent real-world domains.

**Positioning.** The supplied Darwiche and Ji framework supplies the explanation vocabulary. Conflict and correction duality is related to Reiter-style diagnosis and standard MUS/MCS analysis. Synthesis unrealizability likewise concerns an empty candidate space. The methods here apply these ideas to indexed observations with a fixed finite background. We claim no new theorem of diagnosis or general synthesis algorithm. This is a conceptual mapping to the supplied references, without a new literature review.

**Next decision.** Preserve the proof archive and the negative controls. The result does not justify a broad claim that all-MUS guidance is the best way to improve learning. Before attributing benefits to the explanation, any future comparison would need the same feature acquisition rule for every student and a strong likelihood-based learner. No follow-on campaign was launched.

The accompanying package includes a selector demonstration, an internal discussion deck, the frozen protocols, per-history certificates and replay instructions.
