# Can a network learn from its own reasons?

**ReasonForge · LR-01 through LR-17 · Research discussion for Professor Adnan Darwiche · 14 December 2026**

A neural decision can have several sufficient explanations. If the network relies on the wrong ones, can the structure of those explanations guide the next weight update better than direct knowledge of the task?

We studied this question in small Boolean domains where we can enumerate every completion. In earlier studies, explanations sometimes improved the choice of a symbolic teacher. In LR-17 we removed the teacher and used the network's own prime implicants to change the training loss and to rank proposed updates.

### Main result

On 24 tasks with the same sequence of labeled examples, refreshing all neural terms reduced final error by 2.08 percentage points relative to shuffling their membership. The estimate rests on five non-ties. Against direct semantic constraints, the difference was 1.82 points with a paired interval spanning harm and benefit. **Neither of the two prespecified routes to a positive LR-17 conclusion passed.**

![Error across training blocks](curve.png)

The right panel also allows query selection to vary. Under that budget direct rules achieved 20.57% error, refreshed terms 21.09% and formal update selection 23.44%. Giving a learner independently justified rules is already a strong intervention.

### Question for discussion

Which property of the set of sufficient reasons should affect optimization once the learner already knows some valid sufficient conditions? Our current aggregation weights every distinct prime term once. The resulting emphasis depends on overlap, class geometry and the behavior of a partially trained model. Its mathematical exactness supplies no guarantee that this weighting will improve learning.

## Why separate three uses of explanations?

**Discovery.** An explanation can identify a region to inspect. Overlapping explanations can all be refuted by one observation. The number refuted therefore need not measure the information gained. In LR-12–14, combined acquisition refuted 187 original classifier regions versus 153 for entropy. Unique original error witnesses were 127 versus 125. Held-out error differed by −1.25 points [−5.31, +2.81].

**Family diagnosis.** An explanation of inconsistency concerns a specified family H and observations. Every member h has a set of errors E(h). Observations S reject H exactly when S intersects every E(h). Minimal hitting sets are minimal conflicts (MUS). Inclusion-minimal error sets are minimal corrections (MCS). This established duality can guide expansion of H. It does not explain why a particular neural decision occurred.

**Neural optimization.** Fix a network and a binary input. For its predicted class, find all inclusion-minimal sets of matching literals that guarantee that class on every completion. Their disjunction represents the complete reason at that input in this Boolean setting. LR-17 uses the union of such prime terms across inputs and both predictions. A given prime enters the loss once even if many inputs share it. This aggregation is a design choice.

### What the earlier teacher experiments established

LR-16 recorded 10.31% versus 14.22% clean student error for all-MUS versus distance. The policies used the sixth sensor 13 versus zero times. One corrupted label reversed the ordering. The subsequent matched replay equalized sensor access. Of 640 neural fits, 628 exactly reproduced the teacher on all 64 inputs. Every fit reproduced every teaching label.

On a separate 24-target panel after three updates, MUS guidance reached 2.34% error, distance 7.81%, probability 3.39% and verified replay 5.99%. One target explained the entire lead over probability. Adding conflict bonuses to a probabilistic controller later changed eight decisions and added one mistake. A conflict establishes incompatibility under assumptions. It cannot uniquely diagnose its cause.

These findings motivate different controls for example acquisition, teaching and direct neural feedback. We make no priority claim about the formal foundations.

## E01 · What would a successful edit mean?

Start from a hand-constructed tanh network computing A OR C. The independent specification is A OR B. Three unused binary variables replicate each assignment eight times. Check every one of the 64 decisions. The initial network errs on 16.

For a positive region R, the worst-case training loss is the largest positive-class logistic loss over its completions. The preservation and construction arms use this loss on A and B respectively. The region arm uses the correct label on every completion of C. The invalidation arm trains on a single negative witness with C true. Independence penalizes mean squared differences between predicted probabilities at C-flipped inputs. Combined sums all five objectives. All six start at identical weights and take 32 SGD steps.

| Final objective | A sufficient | B sufficient | C sufficient | Errors / 64 | C flips / 32 |
|---|---|---|---|---:|---:|
| Initial | Yes | No | Yes | 16 | 16 |
| Preserve A | Yes | Yes | Yes | 16 | 0 |
| Invalidate C | No | No | No | 22 | 4 |
| Repair C region | No | No | No | 16 | 16 |
| Construct B | Yes | Yes | Yes | 16 | 0 |
| Independence | Yes | No | Yes | 16 | 16 |
| Combined | Yes | Yes | No | 0 | 0 |

### A counterexample to an easy success criterion

At step two the single-witness update already refuted C and preserved A. Thirteen errors remained. By step 32 it had lost A and increased total errors to 22. Conversely a classifier can predict positive everywhere, satisfy both positive rules and have zero C dependence. It still predicts all 16 negative inputs incorrectly.

Sufficiency here checks every completion. A sufficient term may cease to be minimal if the classifier becomes constant. Probability invariance is a soft penalty. We report hard paired flips separately. The combined run solves this fully supervised fixture, with no held-out generalization claim. Its ingredients are familiar worst-case losses and consistency constraints. The example establishes that their intended properties are distinct.

## E02–04 · The controlled learning problem

We generated eight signed variable permutations of each rule below, requiring 24 distinct truth tables. The learner knows only the two positive implications A and BD and invariance to C. In particular, it receives no negative rule completing the truth table.

| Stratum | True positive condition | Fresh minus shuffled | Fresh minus rules |
|---|---|---:|---:|
| 1 | A or BD | 0.00 | −7.81 |
| 2 | A or BD or (¬D and E) | +0.78 | +3.91 |
| 3 | A or BD or BE | −7.03 | −1.56 |

Differences are points of held-out error with fixed examples. The contrast with shuffled groups is concentrated in stratum 3. These are post hoc descriptions. Permutations share Boolean templates, so the panel has only three structural families.

### Split and supervision

Within each task, reserve four of 16 ABDE contexts with all four C,F completions, leaving 48 pool inputs. Some contexts can be equivalent for a specific function. One label per pool context starts training with C equal to the label. This deliberately induces a shortcut. F is an unannounced irrelevant variable. The simulator constructs the biased sample. Only the resulting examples are exposed for training.

Each paired branch starts after 16 ordinary full-batch SGD updates on 12 labels. Every block adds three new labels, then takes eight steps at rate 0.20. Four blocks reach 24 labels and 48 accepted updates including warm-up. All networks use six inputs, 12 tanh units, one logit, double precision, zero momentum and the same initialization per task. No hyperparameter search.

### Information boundary

All arms have the same pool and rule budget. The plain baselines ignore rules. Direct semantic training uses them without neural explanations. The learner may inspect its own predictions on the entire cube to extract reasons. Training labels and gradient losses use pool points only. Rule containment of a neural term can be checked over the cube from the rule itself. This is a transductive finite-domain evaluation. We scored reserved labels after training. No additional annotation or teacher was available to the formal arms.

## How the explanations change gradients

Let L denote mean logistic loss on all observed labels. Let S average worst positive-class losses on the pool regions A and BD and add the mean squared probability difference across C-flip pairs in the pool. The semantic control minimizes L + S.

For each prime term R with observed support, take the maximum **true-label** loss among its observed members. Let G be the average of these maxima. The refreshed treatment minimizes L + S + G, holding memberships fixed within each block. Gradients pass through the selected losses. Discrete extraction itself is outside differentiation. A formal guarantee is checked by enumeration after an update. It does not follow from reducing a surrogate.

### Membership and timing controls

- **Frozen** uses the warm parent terms throughout. **Fresh** recomputes before every block. **Single** takes a largest-support term on the pre-query transcript.
- **Shuffled** permutes observation identities within recorded label class. It preserves group sizes, overlaps and participation counts up to renaming within that state. Different updates subsequently produce different networks. Unobserved identities are separately permuted for acquisition.
- **Trigger** additionally includes newly appearing positive primes contained entirely in the union of the two validated regions in the average of semantic maxima. This changes their relative weights. It does not add oracle labels.
- **Maximum** adds one global maximum over observed losses to L + S. This checks whether isolating the hardest example suffices.

### Other optimization and acquisition controls

Ordinary training minimizes L. Three controls weight examples by one plus the probability assigned to the wrong class, input logit-gradient norm or current mistake indicator. Weights refresh per block. Projection removes the component of the BCE gradient opposing the semantic gradient whenever their inner product is negative.

Fixed runs share the entire ordered transcript. Active ordinary uses that random order. Probability, mistake replay and both update selectors query low margins. Gradient uses input sensitivity. Semantic, global maximum and projection prioritize C disagreements then low margins. Term policies prioritize membership in already contradicted terms with a smaller contribution from all terms and a margin tie-break. Oracle answers arrive only after selection. Equal label counts leave unequal search costs.

## Selecting an update by its verified effects

At the start of each block clone the current weights five times. Generate eight-step candidates using ordinary training, verified error replay, direct rules, refreshed terms and gradient projection. Evaluate every candidate under both scores. The selectors start with the same menu generator. Later menus can diverge as their weights change.

The regression-penalized control scores a proposal by observed corrections minus twice the number of observed regressions, minus 0.1 times final observed BCE. It is a soft constrained-repair comparator. Its menu includes the reason-based candidate. This isolates scoring given access to that candidate.

The formal selector adds the following quantities to that score, with fixed exploratory coefficients.

| Effect | Definition on available evidence | Weight |
|---|---|---:|
| Preservation | All pool members of previously validated positive primes remain positive | +1 |
| Refutation | Count contradicted old primes with at least one changed pool prediction | +0.5 |
| Construction | Count newly sufficient validated positive primes with a previously negative pool member | +1 |
| Migration | Count previously invariant C pairs that now flip | −0.5 |

Validation requires containment in the supplied positive rules. Preservation can hold vacuously. Refutation alone need not fix the original witness. Counts can overlap. Migration in the score concerns C. We also record new dependencies on F separately, unseen by this score.

### Did the intervention actually change choices?

On the formal selector's own fixed-label path, the two scores selected different candidates in 28 of 96 blocks. On the active path this happened in 16. The stand-alone projection arm removed opposing components on 268 of 768 fixed-label steps and 248 active steps. These are active interventions. Their effect on a particular decision need not imply better final performance.

Each selector computes 40 candidate steps per block and accepts eight. Single-path methods compute eight. The two selectors match each other's search budget. Across all 24 fixed runs the formal and constrained selectors took 0.86 and 0.94 seconds inside the measured blocks, versus 0.24 for fresh and 0.23 for direct rules. These short local timings exclude serialization and warm-up. They cannot establish efficiency.

## Held-out results and decision

Each entry is mean final error in percent across 24 tasks. The common warm parent averaged 35.68%. Each column represents 384 decisions, with 16 correlated predictions per task.

| Update policy | Same examples | Equal label budget |
|---|---:|---:|
| Ordinary | 28.39 | 28.39 |
| Probability weighting | 27.60 | 26.56 |
| Input gradient | 27.60 | 25.26 |
| Verified mistake replay | 27.60 | 25.78 |
| Direct semantic rules | 23.18 | 20.57 |
| Global maximum plus rules | 24.22 | 25.78 |
| One prime | 22.40 | 22.66 |
| Frozen prime groups | 22.14 | 22.14 |
| Refreshed prime groups | 21.35 | 21.09 |
| Trigger on new validated terms | 21.35 | 20.57 |
| Shuffled groups | 23.44 | 25.78 |
| Gradient projection | 28.13 | 25.52 |
| Regression-penalized selection | 24.48 | 23.96 |
| Formal selection | 20.83 | 23.44 |

### Prespecified fixed-example comparisons

| Treatment minus control | Points | 95% interval | Wins / ties / losses |
|---|---:|---:|---:|
| Fresh minus shuffled | −2.08 | [−4.43, −0.26] | 4 / 19 / 1 |
| Fresh minus direct rules | −1.82 | [−7.29, +3.13] | 4 / 16 / 4 |
| Formal minus constrained | −3.65 | [−8.33, +0.52] | 6 / 17 / 1 |

The screen required at least two points lower mean error and a negative upper endpoint. Fresh needed both controls. It passed only shuffled. Formal selection missed the interval requirement. With active acquisition, fresh beat shuffled by 4.69 points but trailed direct rules by 0.52. Formal selection trailed direct rules by 2.86 [0.52, 5.47]. Secondary contrasts cannot replace the primary ones.

## Beyond accuracy

We checked all 729 ternary cubes independently for each of 2,688 updated networks. A term is prime when its region is monochromatic and dropping any fixed literal destroys that property. A term is semantically defective if any completion contradicts its prediction under the synthetic truth. Certified coverage is the fraction of all 64 inputs covered by at least one entirely correct prime. A correct decision can lack such a term. Full truth is used only for this retrospective audit.

| Fixed examples | Defective / total primes per model | Coverage | C flips | Relapses |
|---|---:|---:|---:|---:|
| Ordinary | 4.96 / 12.21 | 74.5% | 26.2% | 2 |
| Direct rules | 1.96 / 5.38 | 76.4% | 2.2% | 6 |
| Frozen | 1.33 / 5.29 | 84.7% | 1.6% | 6 |
| Fresh | 1.25 / 5.29 | 85.5% | 1.7% | 5 |
| Shuffled | 1.42 / 5.92 | 85.4% | 2.2% | 8 |
| Formal selection | 1.50 / 5.42 | 84.3% | 2.6% | 4 |

Fresh and direct rules each satisfied A on 23 tasks and BD on 23. Fresh introduced 47 held-out regressions and corrected 102 errors over four transitions. Direct rules introduced 56 and corrected 104. A relapse counts a previously corrected point turning wrong again. Ordinary training had fewer opportunities to relapse. Fresh introduced 43 new F-pair disagreements across transitions versus 40 for direct rules.

### Timing of feedback and efficiency

Fresh versus frozen yielded −0.78 points [−3.13, +0.52], with 22 ties. Validated new terms appeared before 30 of 96 trigger updates. Trigger and fresh tied on final error on every fixed task. Trigger had seven relapses versus five for fresh. Under active acquisition the difference was −0.52 [−1.82, +0.52].

Twelve fixed fresh tasks ever reached at most 12.5% error, as did twelve shuffled and ten direct-rule tasks. Among those reaching it, fresh averaged 15.75 labels and 26 updates, shuffled 15.50 and 25.33, rules 17.10 and 29.60. These conditional means omit non-reachers. They provide no clear sample or update efficiency advantage.

## Why a bootstrap interval and a sign-flip test can disagree

The earlier LR-16 matched E1 comparison used 40 tasks. All-MUS minus distance produced 32 zero differences. The other eight differences, in numbers of mistakes out of 16, were **+1, −4, +1, −5, −3, −3, −1, +1**. They sum to −13 over 640 decisions, or −2.03125 percentage points.

The paired percentile bootstrap resamples observed tasks with replacement within each of four strata. It carries observed directions and magnitudes together into each resample. Its central 95% interval for the mean was [−4.22, −0.16] points. Gains were concentrated in XOR. With only ten observations per stratum the empirical distribution is coarse.

The supplementary exact sign-flip calculation holds the eight magnitudes fixed. Assuming independent exchangeability of the two methods within pairs under the null, it enumerates every direction assignment. Of 256 assignments, 34 yielded an absolute sum at least 13. The two-sided value is **34/256 = 0.1328125**. This is a magnitude-weighted sign-flip test, distinct from counting wins alone.

Both use the paired mean. The bootstrap approximates sampling variation around the observed empirical distribution. The test constructs a symmetric null distribution conditional on the observed magnitudes. The percentile interval does not invert that test. Neither calculation resolves sparse evidence or justifies choosing the more favorable answer.

### The same risk in LR-17

We resampled paired tasks within each of three strata 10,000 times with seed 1817. The three fixed primary contrasts have five, eight and seven nonzero differences. Their supplementary sign-flip values are 8/32, 154/256 and 26/128 respectively. Even the apparent advantage over shuffled membership is sensitive to the inferential method.

The screen is exploratory. No familywise correction, multi-architecture replication or independent confirmation is claimed. Each task couples a truth table, split and initialization. The same structural templates recur. Earlier study outcomes motivated these controls, and comparisons across studies are descriptive.

## Evidence across the research program

This chronology draws on archived reports and the project ledger. The studies use different targets, budgets and units. Their estimates cannot be pooled as independent replications.

| Study | Finding that changed the research question |
|---|---|
| LR-01 | Four discovery and learning differences stayed below the two-point screen. Ordinary augmentation also transferred across nuisance tags. |
| LR-02 | On 128 new parents, preservation gained 0.547 points over interaction examples and 0.010 over same-class regrouping. |
| LR-03 | Across five rounds, reason ranking lost 1.131 points to fresh errors and 1.336 to shuffled ranking. Optimizer resets mattered in development. |
| LR-04 | Strict preservation blocked 95 of 100 proposals. A post hoc equal-count random verified-error control matched or exceeded training on the defective union. |
| LR-05 | Joint unit edits could succeed when singletons failed. Fourteen edits with zero observed damage broke at least one withheld decision. |
| LR-06 | Integer optimization matched 541 frontier points. Complete feedback missed the cost requirement against point checks. Later phases stayed closed. |
| LR-07 | Early-warning correlations 0.361 and 0.216 fell below 0.50. Internal collisions and transfer depended on reachability restrictions. |
| LR-08–10 | Four feedback contrasts missed confirmation. Gray recoding changed reachable multiplicity in all 224 models while predictions and floors stayed fixed. |
| LR-11 | On tasks with multiple mechanisms, complete guidance differed from the combined control by +0.13 error points. Explicit invariance remained competitive. |
| LR-12–14 | Counting refuted terms overstated differences in unique witnesses. Entropy recovered all 40 realizable targets. Exact compilation depended on family adequacy. |
| LR-15 | Hybrid rejection improved over entropy but other controls found more family failures. An expanded grammar accommodated the target types. |
| LR-16 and follow-ups | Exact family conflicts could guide a teacher. Matched neural fits largely copied its choices. Probability was a strong rival. |
| LR-17 | The network's own explanations directly changed optimization. The joint comparison against independently supplied semantics remains unresolved. |

## Scope of the claim and research decision

Earlier ReasonForge work also examined counterexample discovery, certification and repair. Inclusion-minimal nominations improved yield against certain sparse synthetic controls under limited nomination budgets. The project has not demonstrated a general external discovery advantage. Exhaustive search, candidate access and computational cost change the claim. Receipt interventions illustrated why minimality must specify the target predicate. A triple could be minimal for a particular output while a singleton already caused a generic error.

The earlier repair investigation found nonmonotonicity in 23 of 24 parents and diminishing-return violations in 18. Its progression rule failed. Projection never activated there. In LR-17 the projection intervention did activate. These experiments have different objectives and cannot be combined into a single efficacy estimate.

### What is established

1. Exact Boolean prime extraction can feed a neural training objective and can alter selection among proposed weight updates without using a symbolic teacher.
2. A single refutation can coexist with severe residual error. Preserving, constructing and invalidating sufficient conditions answer different questions.
3. In LR-17, an advantage over ordinary supervision or shuffled groups alone does not establish an advantage over direct semantic constraints.

### What remains open

The strongest unresolved hypothesis is that prime structure helps identify which independently justified constraints to enforce at which stage. The present feedback gives equal weight to overlapping terms. It may amplify frequent patterns, create dependence on arbitrary representation choices or reward vacuous preservation. Our controls cannot separate every component of the combined selection score.

**Recommendation for discussion.** Treat the current work as a reproducible empirical study with mixed results. Seek specialist feedback on the unit of explanation and the appropriate matched control before making a positive algorithmic claim. Independent comparison of hybrid teaching against strong probabilistic policies and controlled transfer to real data remain separate future priorities. Neither is claimed here.

### Evidence record

The local archive includes the LR-17 protocol at 961cfe2, training implementation at 2b44ea1 and numerical record at 9cfa112. The direct directory contains the state table, contrasts, toy trace, verification code and reproduction instructions. The project ledger links the preceding individual reports. This internal document has not been submitted, sent or publicly released.
