# Do complete reasons accelerate neural repair?

**ReasonForge · LR-06 · 13 December 2026**<br>
A controlled study of last-hidden-unit interventions on 16 archived classifiers

**We recovered the entire finite trade-off between corrections and regressions.** A specialized integer solver matched all 541 LR-05 Pareto points. The more difficult question was whether a logical description of a new mistake helps the solver locate a minimum repair.

**The answer depends on the control.** Complete-reason feedback used fewer constraints and less time than submitting the full specification up front. Asking for just one violated inequality at a time was faster still. An ordinary neighborhood produced the same sequence of candidate edits as complete reasons on every request.

![Time relative to direct and point feedback](performance.png)

Each dot compares the sums of two request medians within a parent. Below one favors complete reasons. The two colors use different denominators.

**Decision.** A passed. B failed the prespecified comparison with point feedback. Stop before C–E. The evidence supports lazy constraint generation here. It leaves open whether logical structure can improve initial learning or representation design.

## 1 · Two different optimization problems

Each LR-05 parent maps 17 bits through ReLU layers of widths 32 and 16 to a scalar. Each finite table has two fixed tags with 256 assignments of eight varying bits apiece. Switch and AND-OR have eight parents each, seeds 10101–10108 and 10109–10116. Within each table 32 biased training anchors shaped the original fit. The experiment can consult the independent synthetic target on all 512 rows. This is a known design domain.

Write G for originally correct rows and E for the others. Binary zⱼ = 1 removes the output contribution of hidden unit j. The prediction is one exactly when

**b + Σⱼ (1 − zⱼ) hⱼ(x) wⱼ > 0.**

This preserves the LR-05 tie rule. No activations upstream of the intervention change. Removing an output contribution is equivalent here to ablating that last hidden unit.

**E01 · Trade-off.** For each integer d from zero through |G| maximize corrected rows in E subject to at most d errors in G. A breakpoint occurs when achievable correction strictly increases. Matching the objectives allows different masks attaining the same pair.

**E02 · Minimal intervention.** Require all of G and a designated B ⊆ E to be correct. Minimize the number of cuts, breaking ties by ascending integer mask with unit zero the low bit. For each parent take B as one row, first the lowest error index, then the lowest error corrected by the archived zero-damage optimum. The second is a deliberately feasible control. Neither policy sees a known solution.

The first error was row 3 in all 16 parents. All 16 requests were infeasible. This concentration sharply limits the diversity of the challenge. The controls cannot estimate feasibility on randomly selected errors either. Both strata remain in the comparison.

## 2 · Exact finite guarantee

For each row multiply the bias and each fixed product hⱼwⱼ by S = 2³⁶ and round separately to the nearest integer. With resulting integers β and tⱼ, the signed correctness condition for binary target y is

**(2y − 1) [β + Σⱼ (1 − zⱼ) tⱼ] − y ≥ 0.**

The unit offset implements strict positivity. Each original feature table was replayed exactly. For all 16 parents the exhaustive minimum absolute floating margin exceeded 17/S plus 100 machine epsilons times the largest row sum of absolute contributions including bias. The smallest observed margin was 6.36 × 10⁻⁸. This conservative separation covers rounding for these fixed float64 tables under ordinary floating arithmetic. The integer optimizer operates within signed 64-bit bounds. No comparable separation claim is made for wider networks.

**Branch bound.** Write the signed row as a constant plus a linear function of cuts. At a partial assignment add every remaining positive coefficient to its current score. This upper bound permits mutually inconsistent completions across rows, so it can only overestimate correctable errors and underestimate unavoidable damage. If an incumbent at the damage lower bound already matches the correction upper bound, no descendant improves any cap. Otherwise branch on both states. For minimum cuts prune impossible mandatory rows and branches unable to improve the incumbent pair of edit count and mask. Future cuts can only increase these keys.

**Independent check.** The solver received no archived frontier or incumbent. Its 16 calls visited 1,447,462 nodes. Loading and building took 0.072 s in aggregate, solving 0.433 s and auditing 0.113 s. Every one of 5,713 cap objectives agreed with the prior exhaustive census. All 541 breakpoint masks passed PyTorch replay. This is an exact result on the stated intervention family. It says nothing about optimal continuous edits or new inputs.

## 3 · A generic MILP under a one-second limit

The generic solver uses keep bits and maximizes the sum of binary correction indicators on E. For signed logit L and threshold τ = y × 10⁻⁷, impose L ≥ τ on G and L ≥ τ − M(1 − q) on E. M is the positive part of τ minus the row minimum obtained by retaining negative signed contributions. The latter inequalities require correctness when q = 1. The numerical tolerance can change the feasible set. We replay each returned edit and retain the parent as fallback.

For each larger width we fit four fresh float64 networks on the same four seed blocks, 10101, 10102, 10109 and 10110, using 120 Adam updates at 0.01. No exhaustive wide search. Each instance received one single-thread HiGHS call at zero damage.

|Width|Calls|Timeouts|Corrections / errors|Upper total|Median solve ms|
|---|---:|---:|---:|---:|---:|
|16|16|5|80 / 2,495|86|370|
|32|4|4|19 / 634|516|1,003|
|64|4|4|24 / 657|579|1,004|
|128|4|4|55 / 649|609|1,007|
|256|4|4|21 / 642|641|1,018|

At width 16, 13 replayed objectives matched the true optimum and 11 runs reported numerical optimality. At larger widths the upper count simply sums individually reachable errors with 10⁻⁸ slack, ignoring conflicts and preservation. The resulting gaps of 497, 555, 554 and 620 are loose. Width 256 seed 10102 returned no incumbent. Infinite and unavailable solver gaps remain in milp.csv. No scaling trend follows from these timeouts.

Median matrix preparation took 0.29–0.81 ms across widths. Median checking including storage took 1.08–3.52 ms. Process peak RSS reached 345.25 MiB, shared across runs. Numerical gaps concern solver indicators. For example 10103 scored six indicators and seven replayed corrections. Solver status cannot replace replay.

## 4 · Minimality lives in intervention space

We filtered the prior zero-damage census by the target row and retained every feasible mask. A feasible set is inclusion-minimal if no proper subset is feasible, including subsets more than one deletion away. Minimum cardinality implies this property. The converse fails. A necessary cut belongs to every feasible mask. Two individually possible cuts are incompatible if no feasible mask contains both. These quantities are undefined for infeasible requests.

**10102 · Row 29.** Among 40 feasible interventions, six are inclusion-minimal. Only two use the minimum five cuts, masks 20549 and 20832. Mask 4840 uses six and remains inclusion-minimal. Every solution cuts units 6 and 12. Units 2 and 4 each occur but never together. There are five such forbidden pairs. These are properties of this specific B, G and intervention family.

**10108 · Row 165.** The LR-05 example survives the stricter question of minimum edit count.

|Units removed|Errors corrected|Correct decisions lost|
|---|---:|---:|
|0 alone|2|3|
|9 alone|3|4|
|0 and 9|3|0|

There are 836 feasible masks, 34 inclusion-minimal masks and exactly one minimum-size mask, 513. Neither unit is necessary across all feasible solutions. A unique shortest repair need not identify a universally required mechanism.

Across feasible controls minimum size ranges from two to five. The full alternatives and incompatibilities are in certificates.json. These sets describe ways to satisfy a repair specification. Input sufficient reasons instead describe literal assignments guaranteeing one classifier decision. Deriving the latter does not establish which neurons must change.

## 5 · What the verifier tells the optimizer

Every method has the same features, label access, objective, solver and final checker. Direct submits all required rows. Lazy methods start with B. For each feasible master solution, evaluate all 512 decisions, select the first mandatory violation and add its inequality. Optional expansion is always intersected with still-missing mandatory rows.

At witness x let e be a bit-change mask within its fixed tag. For the **current candidate** enumerate minimal reversal masks T and minimal sets S of fixed literals guaranteeing its prediction. The complete reason holds when some S is untouched. Equivalently no T is wholly contained in e. The code checks both normal forms on all 256 states. A superset of a reversal need not itself reverse the prediction. The formula describes stability under every sub-edit.

|Policy|Additional submitted rows|
|---|---|
|Point|None|
|Near|Same-tag distance one|
|Sufficient|First prime term in mask order|
|Complete|Union of all prime terms|
|Contrast|Minimal reversal endpoints|
|Hybrid|Complete union and reversal endpoints|

The common extraction routine computes both forms even when a policy uses only one. Implementation costs reflect this choice. A reversal endpoint or a row inside the reason may already be correct. Its membership in the specification supplies the obligation. The reason only chooses when to submit it.

**Why this is sound.** Each master relaxes the final problem. Infeasibility transfers to the full specification. A master optimum passing full verification is globally optimal because any better full solution would also satisfy the master. A failed candidate forces at least one new required row, so termination follows on this finite domain. No assumption transfers an original prediction to a modified network. We expand regions into rows and make no claim of symbolic compression across edits.

## 6 · Fewer rows than direct, more than point

All 224 policy–request combinations agreed with the census on the exact mask or infeasibility. Counts below include each request once. Unique rows are counted within request, submitted rows include resubmission. Checks count feasible candidate masks verified across the entire table. Times are medians across requests of within-request medians, split by request type.

|Method|Calls|Checks|Unique|Submitted|First µs|Control µs|
|---|---:|---:|---:|---:|---:|---:|
|Direct|32|16|11,426|11,426|15.0|1,167.6|
|Point|68|52|68|130|7.9|87.1|
|Near|65|49|239|399|7.8|112.0|
|Sufficient|65|49|597|881|7.9|338.9|
|Complete|65|49|612|907|7.9|338.6|
|Contrast|68|52|190|341|7.9|299.9|
|Hybrid|65|49|723|1,091|7.8|371.6|

**Frozen gate.** Within each family require complete/direct median paired time ≤ 0.80, or row ratio ≤ 0.80 without higher time. Require at least six of eight wins on that resource and an advantage over point on the same resource. Sum request medians per parent before taking paired ratios.

|Family|Time vs direct|Rows vs direct|Time vs point|Rows vs point|
|---|---:|---:|---:|---:|
|Switch|0.418|0.0377|3.168|6.467|
|AND-OR|0.313|0.0443|3.679|8.000|

Complete won on time against direct in 7/8 parents per family and on rows in 8/8. Both point comparisons failed in both families. The three saved calls over point came from just two requests. Near matched that saving.

**Descriptive deadline check.** Using observed medians, at 250 µs direct would finish 17/32 requests, complete 21, near 29 and point 32. This retrospective cut is illustrative. We did not interrupt runs or measure partial incumbents at that deadline.

## 7 · When does a richer explanation change search?

A single verified row already excludes every intervention violating its signed threshold. For each of the 33 complete-feedback events we enumerated all masks satisfying the active master. We counted those lost to the witness and then those lost to additional inequalities. The latter count was zero at 28 events. Five positive events occurred in four parents. Events share search histories and are not statistical replicates.

**More pruning without faster discovery.** In 10108 the first master for row 165 returned mask 2. Witness 295 had one sufficient term, mask 81, fixing bits 0, 4 and 6. Of 34,960 surviving edits, its single inequality eliminated 31,620. Seventeen additional rows eliminated 1,236 more, leaving 2,104. Both point and complete next returned mask 513. Their median times were 52.6 and 167.4 µs. Eliminating inferior alternatives need not affect the next optimum.

**A case where the next step changes.** In 10109 the first request left 4,576 masks. A witness eliminated 4,368 and the complete block eliminated the last 208. This proved infeasibility in two calls compared with three for point. Near also needed two. Its median was 86.1 µs versus 192.9 for complete. In 10105 the feasible control saved two calls over point.

**Weak separation of the formal treatments.** Just three of 33 events had multiple prime terms. Complete, first-term and near traversed identical candidate-mask sequences on all 32 requests. Different submitted rows can produce the same preferred edit. The study has limited leverage on the value of an entire family of implicants.

**Scope.** Eleven randomized-order repetitions after warm-up per policy and request measure local timing scatter only. All tasks reuse known synthetic parents. End-to-end times include row assembly, verification, extraction and native calls, excluding shared table preparation, storage and independent audit. No fresh generalization, human semantics or continuous repair was evaluated.

## 8 · Scientific disposition

**Established.** A finite intervention problem can have multiple incomparable minimal solutions, a unique cheapest joint edit and no universally necessary cut. A valid feedback block can eliminate additional masks. The relationship between extra exclusions and saved solver work depends on which surviving masks would otherwise be preferred.

**Unresolved.** Is there a representation of a region that cheaply constrains many edits without expanding it into rows? Does redundancy between prime terms predict a benefit over local neighborhoods? A stronger test would need genuine variation in this redundancy, independent semantic evidence and a resource-matched comparator. Nothing here establishes that adding logical structure improves the learned representation.

**Decision.** The direct comparison alone was favorable. The predeclared point control prevents attributing that advantage to explanations. Do not advance to generalization and preservation, weight changes or CNNs under LR-06. Preserve this as a finite solver result and an informative negative comparison. A standalone claim of superior explanation-guided repair is unwarranted.

The earlier evidence on counterexample learning, compositional repair and discovery remains separate. In particular, LR-05 observed regressions outside the enumerated domain for 14 of 16 zero-damage repairs. LR-06 never consulted those evaluation rows. Exact training-domain protection cannot resolve that limitation.

### Evidence map

- protocol.md and phaseB.md give the two locks. reproduction.md describes the replay boundary.
- exact.csv and frontiers.csv give all budget summaries and breakpoint masks. milp.csv retains numerical statuses and gaps.
- minimal.csv and certificates.json give specifications, solutions, incompatibilities and every lazy trace. feedback.csv gives surviving-set transitions.
- methods.csv, timings.csv and gates.csv separate work counts, raw timing and progression.
- discussion.pdf contains five questions for Professor Darwiche. directions.md retains unactivated hypotheses beyond repair.
