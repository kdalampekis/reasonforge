# What reaches the learner?

**ReasonForge · LR-02 · 13 December 2026**
Technical report for discussion with Professor Adnan Darwiche

**A preservation loss improved prediction, but the original logical grouping had little measurable incremental value.** On a new synthetic task, adding a penalty on independently legitimate reason regions improved shifted accuracy by 0.547 percentage points. Randomly redistributing exactly the same region members within class, preserving each group size, gave almost the same result. The difference was +0.010 points, with a marginal paired interval of [−0.058, +0.079].

![Independent paired effects](effects.png)

Each dot represents a block of eight parents. Diamonds are means and lines show marginal 95% block bootstrap intervals. Positive values favor the preservation arm. The two-point practical screen lies beyond the observed mean effects.

**Scientific decision.** Retain a bounded finding about preservation and the limits of grouping. No registered practical superiority claim passed. No equivalence theorem follows. Regrouping preserves the explanation-dependent choice of examples and multiplicities. This experiment isolates the additional value of the partition conditional on that choice. It cannot remove all explanation information.

**Evidence.** We audited all 4,096 historical intervention opportunities, trained 48 pilot parents and 128 new evaluation parents, and verified 3,760 model states in total. The resulting 240,640 anchor-level families are measurements on these networks, not independent trials. No official test data, paid services or external evaluation datasets were used.

## 1 · Why the old rule failed

A complete reason R at a binary anchor is the disjunction of all its matching prime implicants. On a full product, R holds at edit E exactly when no submask of E reverses the model. The unchanged literals admit precisely the submask completions. Finite deletion then gives a minimal sufficient subset. Equivalently, no support of a prime clause lies entirely inside E. This is the established SR/NR dual description, conditional here on a fixed serial tag.

The LR-01 rule preferred an exit from R for a same-target intervention. With an opposite-labeled donor it sought to stay inside R, hence preserve the old decision and reveal an error. We replayed every preference and all 256 assignments per anchor using only the original training cubes.

| First successful relaxation | Exit | Stay | Total | Already offered an error |
|---|---:|---:|---:|---:|
| Original menu | 1,235 | 346 | 1,581 | 1,519 |
| Any nuisance edit at fixed donor | 288 | 242 | 530 | 136 |
| Any core with required label | 525 | 801 | 1,326 | 369 |
| Only by dropping label requirement | 0 | 659 | 659 | 362 |
| Impossible even without label | 0 | 0 | 0 | 0 |

Of the 2,515 misses, **867 already offered an actual error**. Of 1,235 feasible exits, 62 menus offered no reversal. An exit invalidates a guarantee. The same prediction may still arise by another route. Staying inside while changing truth is impossible in the 659 cases where the whole region has the anchor label.

Each original fixed-size menu was complete. There were no search misses, miscomputed memberships, timeouts or unresolved slots. Changing donor can change identity. The ordered relaxation identifies feasibility boundaries, not mutually independent causal mechanisms. A free witness in the fourth row is inadmissible.

[All witnesses and counts](diagnosis/slots.csv) · [Representative cases](diagnosis/readme.md). For seed 4701, task 0, slot 19, anchor 153 has 32 inside destinations, none with the required new label. The original menu still contains a genuine error.

## 2 · What survives compression

Across the 2,048 historical anchors we found 10,362 sufficient terms and 14,626 necessary clauses. Their two full representations agreed on every assignment. In 524,288 anchor–destination pairs, truncation to one term excluded 63,208 congruent destinations. Two excluded 40,782. Requiring every union feature to match excluded 99,126. The complete formula itself excluded 140,042 destinations that kept the same prediction.

**Illustration.** For (A ∧ B) ∨ (C ∧ D) ∨ (A ∧ E), toggling A and C breaks every term. So does toggling B, E and D. Requiring all five coordinates to agree loses the alternatives. A set of prime clauses encodes all minimal ways of breaking the guarantee. Additional edits may restore the prediction. A single verified input says nothing by itself about its neighbors.

In the old pipeline complete and necessary policies changed just 38 of 4,096 choices. On all 2,515 misses these policies agreed. Against two terms, complete changed 326 choices overall, including 119 on missed preferences. In the new, wider pilot it changed **30.53%** of four-slot selections. Initial gradients had mean cosine 0.956, final parameter displacements 0.925, and 2.60% of evaluation decisions differed. Accuracy improved by 0.171 pp [−0.126, +0.464]. Increasing distinct interventions did not secure an equally large predictive gain.

**Exact information calculation.** Under a uniform prior over all Boolean tables, after conditioning on known point labels each distinct newly labeled row eliminates half the consistent tables. Information gain in bits is the count of novel rows. Under a uniform prior over functions constant within (tag, core), replace rows by orbits. Every orbit in training already has an observed label, so the incremental gain is zero. In the independent panel the interaction batch averaged 217.37 novel rows, or zero new orbit labels. Adding the legitimate penalties exposed 391.02 novel rows under the first accounting. The second remained zero.

These are stipulated priors over deterministic tables conditional on a fixed design. They say nothing about neural weight entropy. The network can improve through changed optimization even when no new independent label is supplied.

## 3 · Experimental contract

**Pilot.** Six seed blocks each pair two architectures and four nuisance rules. Truth is a disjunction of two conjunctions on four core bits. A source is a core plus a serial tag. Four training tags supply 64 labels, one observation per source. Two tags remain unused and two are withheld. Every method may vary four nuisance bits and use training donor labels. The semantic table is reconstructed from these labels. The generator agrees independently on all entries.

**Independent panel.** After selecting the largest absolute pilot difference among five fixed comparisons, we locked a new decision function. When core bit 0 is set the target is bit 1 XOR bit 3, otherwise bit 2. We changed input dimension from 11 to 16 and assigned ten disjoint tags to each of 16 new blocks, with four training, two unused and four withheld. Each parent faces 1,024 evaluation assignments. No fitted weights, generated identities or test feedback were used for method selection on this panel.

Both panels use a single nuisance bit, a disjunction of paired conjunctions, a conjunction of paired disjunctions, or a core-controlled switch. Shortcut output matches training labels with probability 0.94. We evaluate the uniform nuisance shift, the original law and a reversal with 0.06 alignment. Worst group is the minimum over label by shortcut output within a parent. All core patterns recur, so the test concerns new identities and shifts, not unseen core concepts.

**Optimization.** CPU float64 MLPs use two ReLU hidden layers of widths 32 and 16 or a single width-24 tanh layer. Each parent receives 120 full-batch Adam steps. Every continued arm restarts at the same weights with 30 updates. We use the same full training-domain forward per step. Penalty evaluation, active rows and elapsed cost differ. No favorable restarts or discarded parents.

**Proof boundary.** The full product of eight non-tag bits is evaluated separately at each fixed training tag. Classification means strictly positive logit. A second matrix implementation checks finite decisions, including ties. Implications refer to that domain and arithmetic. An input reason is never sufficient evidence of correctness. All legitimate region members must independently carry the corresponding class.

[Exploratory freeze](protocol.md) · [Independent freeze](independent.md) · [Original semantic definitions](../learning/review.md).

## 4 · Learning signal catalogue

Let b(z,y) = softplus((1−2y)z), p = sigmoid(z), h be the final hidden vector. J is half mean original BCE and half corrective BCE. Point arms use matched same-core and opposite-label slots, two of each per anchor except K=2. Fixed random orders resolve ties. Additional treatments use the same label authority.

| Signal | Transformation and intended behavior |
|---|---|
| A · Instances | One, two, union, complete and necessary preferences. Compare random, sparse, gradient, prediction flip, verified, minimum-distance error and maximum BCE. |
| B · Groups | Greedily cover newly satisfied prime terms and violated clauses. The input grouping changes selected examples. Ordinary J still has no explicit pair coupling. |
| C · Regions | Average b per term then per anchor. Uniform, balanced one draw, farthest, most uncertain, highest parent loss and size-matched random masks. |
| D · Relations | Add 0.5 mean squared same-source probability difference or 0.2 mean positive shortfall of signed opposite-label logit difference from one. |
| E · Interactions | Reward new four-state cells for every pair of terms. Compare analogous singleton-literal grouping and finite logit differences including pairs. |
| F · Constraints | For each legitimate term add its largest signed margin shortfall, averaging across terms with factor 0.2. Defective terms penalize originally wrong members under true labels. Joint adds both. Direct uses semantic orbits. |
| G · Probability | Conditional term masses weight BCE or one draw. Compare empirical counts, Laplace-smoothed PSDD plus arithmetic circuit, and identical direct smoothing. |
| H · Representation | Add 0.1 mean squared same-source hidden difference, or 0.1 mean softplus of (negative cosine − positive cosine)/0.2. Targeted freezes the output layer. |

The combined arm adds the relation and legitimate penalties to interaction J. All pieces have separate controls. None of these surrogates establishes logical compliance by optimization alone. We directly rechecked complete regions. Empty constraint families carry zero cost.

The implementation uses established finite reason semantics and the existing probability circuits. It does not claim new formal explanation algorithms. [Executable plans](signals.py) · [Losses](engine.py) · [Exact diagnostics](diagnostics.py).

## 5 · Coverage and pilot outcomes

Coverage counts distinct anchor-relative events reached at least once divided by feasible events in the common menu. SR means term satisfied. NR means a clause violated, including nonminimal supersets. Pair coverage counts reachable joint states for each unordered pair of sufficient terms. None of these counts is a count of newly proven errors.

| Pilot policy | SR % | NR % | Pair % | Shift accuracy % |
|---|---:|---:|---:|---:|
| Random | 53.21 | 55.64 | 51.32 | 82.47 |
| Two terms | 36.17 | 49.22 | 46.80 | 82.83 |
| Complete | 42.88 | 24.97 | 50.87 | 83.00 |
| Term and clause group | 98.32 | 100.00 | 70.85 | 82.17 |
| Term interactions | 98.46 | 96.95 | 79.09 | 82.13 |
| Literal interactions | 63.59 | 78.70 | 54.23 | 82.25 |
| Gradient | 10.56 | 99.85 | 33.46 | 82.78 |
| Mixed differences | 9.53 | 99.97 | 32.93 | 82.99 |

Interaction groups gained 45.25 points of SR coverage over random while losing 0.342 pp of accuracy [−0.720, +0.0003]. They changed 80.13% of slot choices. The representation reached training, yet this operational notion of breadth was a poor objective for these panels.

**Budget and edit controls.** Complete minus two was +0.570 pp [0.281, 0.875] at two slots, +0.171 at four, and +0.195 [−0.203, 0.566] at four with at most one nuisance edit. In the local variant 3,718 of 16,610 feasible clause events were covered. Full availability gave 5,745 of 23,011. Narrowing edits can increase the fraction of some other event types while reducing discovery opportunities.

**Availability.** In the pilot, 1,082 of 3,072 parent anchors had no opposite-truth assignment inside the complete region. At one or two terms the full and two-term policies always agreed. The fixed Boolean fixtures separately cover single, disjoint, overlapping and higher-order terms. Their designed differences are exact logic checks. Trained term counts are observational.

## 6 · Negative results and alternative mechanisms

**Regions.** Uniform region BCE reached 82.85% versus 82.84% for random masks matched in size. Paired difference +0.008 pp [−0.285, +0.338]. One uniform draw per term reached 81.36%, farthest 81.44%, uncertainty 81.08%, largest frozen loss 81.42%, probability sampling 80.97%. The full semantic oracle reached 83.38%. This agrees with the earlier caution that covering a certified region need not improve transfer over comparable masks.

**Probability.** Training-tag nuisance counts with one pseudo-count per code define a normalized right-linear PSDD. Arithmetic circuit evidence gives conditional term mass. The core component is uniform. Weighted model counting checked the exact uniform volume of each term, 2 to the negative number of fixed bits. The weighted PSDD reached 82.69% versus 82.40% empirical, +0.289 pp [0.163, 0.407]. Direct Laplace smoothing produced identical weights, gradients, updates and decisions. No separate inference benefit is identified.

**Relations and representations.** Compared to the identical additional loss on random groups, interaction groups lost 0.244 pp for probability consistency, 0.407 for margin, 0.374 for hidden consistency and 0.305 for contrastive learning. Hidden consistency alone changed 0.45% of evaluation decisions versus interaction J and lost 0.041 pp. Freezing the output layer lost another 0.195. Normalized within-source hidden variance fell from 40.53% in the parent to 25.67% with interaction hidden consistency and 24.62% with random hidden consistency. This ratio measures variation relative to total feature variance. It does not reveal what a hidden neuron means.

**Competing objectives.** Defect training reduced accuracy by 1.286 pp [−2.262, −0.399] versus interaction J despite fully correcting 999 invalid term instances instead of 645. It preserved 8,571 of 10,180 legitimate instances versus 9,357. Joint training lost 0.680 pp relative to preservation alone. Adding the paired relation to preservation changed only 0.44% of evaluation decisions and lost 0.045 pp. More supervision can direct optimization toward locally useful behavior at a broader cost.

[All 49 pilot states per parent including frozen](pilot/means.csv) · [Comparisons](pilot/paired.csv) · [Proof counts](pilot/proofs.csv).

## 7 · Independent comparison

The pilot selection was legitimate-region preservation versus identical interaction examples alone, +0.680 pp [0.362, 1.058]. In the new task each arm receives the same possible training labels. Regrouping shuffles term members within class and preserves the exact multiset, group sizes and penalty coefficient. Only 3 of 6,483 groups retained the same membership. A shuffled group can repeat a member. This removes term-specific joint membership while keeping the original selection frequencies.

| Comparator | Accuracy | Gain of preservation | Marginal 95% interval | Holm p |
|---|---:|---:|---:|---:|
| Same examples alone | 64.28% | +0.547 | [0.356, 0.732] | .00037 |
| Regrouped | 64.82% | +0.010 | [−0.058, 0.079] | .800 |
| Semantic orbit constraint | 65.29% | −0.468 | [−0.899, −0.040] | .114 |
| Uniform oracle | 66.10% | −1.275 | [−1.549, −1.015] | .00012 |

Preservation reached 64.83% versus 59.55% for the parent. Original-law accuracy rose from 83.12% to 83.91%. Worst-group accuracy rose from 18.74% to 28.00%. On reversed alignment preservation reached 46.12%, behind the oracle at 47.78% and verified-error training at 48.40%. Random reached 65.49% on the primary shift, verified errors 65.73%. None of the four registered contrasts met the two-point superiority rule.

**Evidence units.** Each block mean averages eight paired parents sharing sources across tasks and architectures. Intervals use 20,000 paired resamples. All 65,536 joint signs per contrast were enumerated on integer block hit differences, assuming independent blocks conditional on the tag allocation and symmetric differences under the null. Holm adjusts the four two-sided tests. Intervals are marginal, hence the direct comparison's negative interval and adjusted nonsignificance can coexist. The primary gain was positive in 14/16 blocks and leave-one-out means spanned 0.508 to 0.587. Regrouping split 8/8, with leave-one-out means −0.006 to 0.024.

[Registered tests](independent/tests.csv) · [Block estimates](independent/paired.csv) · [All cells](independent/means.csv).

## 8 · What changed inside the learner

**Preservation versus additional exposure.** The interaction batch covered a mean of 223.23 distinct rows per independent parent. Adding preservation brought active support to 420.50. The increase is identical under regrouping. The direct and uniform objectives cover 1,024. The primary comparison therefore changes support as well as the objective. Regrouping is the strongest test of whether original relations matter conditional on that support. At initialization 3,129 legitimate penalties and 2,936 regrouped penalties had a positive hinge.

Changes were real even when accuracy barely differed. The initial gradient cosine between preservation and regrouping averaged 0.974, final displacement cosine 0.987 and disagreement 0.98%. Against examples alone these were 0.822, 0.890 and 4.52%. The gradients are measured at identical checkpoints. Cosines compare whole vectors per parent and are averaged across parents. They describe alignment, not causal mediation.

**Independent finite verification.** Recheck every member against its source label. An originally invalid region counts as fully corrected only when all members are correct, including initially correct ones. Regions overlap. Counts describe anchor-term instances.

| Arm | Kept / 6,483 valid | Fixed old errors / 22,924 invalid | Entire region correct |
|---|---:|---:|---:|
| Interaction examples | 4,934 | 226 | 132 |
| Preservation | 6,270 | 133 | 90 |
| Regrouped | 6,295 | 121 | 80 |
| Semantic constraint | 5,273 | 381 | 204 |
| Uniform oracle | 5,634 | 159 | 124 |

The preservation arm still lost 213 legitimate term instances. A soft maximum hinge provides no logical guarantee. The recheck is the evidence of which properties survived. On held-out sources, any within-core variation fell from 92.08% in parents to 80.19% under preservation, compared with 74.58% under direct semantic constraints. Normalized hidden variance fell from 52.97% to 41.68% and 39.21% respectively.

**Audit correction.** The shuffle metadata filename collided with its post-training reason file. We retained the post-training output, reconstructed the bins independently from frozen seeds and replayed all 128 affected fits. Every one of the 3,840 loss values and all final tensors matched exactly. The saved metadata now uses a separate path. No outcome or threshold changed.

## 9 · When extra terms matter

**Post hoc diagnostic only.** Within a parent and core pattern, count the training tags where the matching anchor has more than two sufficient reasons. Group the evaluation rows for that same core across new tags. For each bin show the fraction of four-slot selections that changed, then the shift accuracy difference of complete versus alternative policies in pp.

| Tags above two | Parent–cores | Changed | vs two | vs random | vs verified |
|---|---:|---:|---:|---:|---:|
| 0 | 269 | 0% | −1.03 | +1.71 | +1.51 |
| 1 | 381 | 8.1% | −0.15 | −0.25 | +0.49 |
| 2 | 556 | 19.0% | +0.78 | −0.90 | −1.26 |
| 3 | 555 | 31.7% | +1.63 | −1.62 | −1.94 |
| 4 | 287 | 43.6% | +2.19 | −1.56 | −2.82 |

The last row might look like support for requiring the full explanation. Yet ordinary interventions did better. The first row differs despite identical local choices because all cores share trained parameters. These groups depend on the learned parent, can mix difficulty and architecture, and are not independent. In the pilot the four-tag gain over two was only +0.26 pp and the intermediate bins were nonmonotone. No subgroup opens a new claim.

Across the independent panel complete beat two by 0.797 pp, positive in all 16 blocks, but trailed random and verified training. This is secondary evidence. The primary comparison and four-test correction remain unchanged.

**Recommendation.** The evidence supports a useful preservation intervention relative to its own example batch. It does not isolate an advantage for the original conjunction grouping beyond the selected multiset. Operational coverage and exposure are intermediate measurements. The strongest unresolved issue is whether selection of legitimate region members or their repeated weighting accounts for the benefit. No intervention here cleanly separates those two. The results do not justify general superiority, a public submission or automatic activation of the other research phases.

[Reproduction and corrections](reproduction.md) · [Pilot subgroups](pilot/subgroups.csv) · [New-panel subgroups](independent/subgroups.csv).
