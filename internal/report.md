# From formal reasons to neural mechanism repair

**ReasonForge · LR-05 · 13 December 2026**
A finite intervention study and three small CNN probes for discussion with Professor Adnan Darwiche

**A safe edit existed in every synthetic parent.** On each of 16 networks we found a subset of last-hidden neurons whose removal corrected at least one original error and preserved every originally correct decision on the enumerated training domain. The guarantee did not extend to withheld inputs. Fourteen of the sixteen edits broke at least one previously correct withheld decision.

![Maximum achievable correction under a damage cap](frontier.png)

Each staircase gives the best attainable correction rate under a damage ceiling for one network, among 65,536 last-hidden ablation masks. The plot shows only the first five percentage points of damage. [Complete frontiers](frontiers.csv) include all nondominated operating points.

**The limits.** Explanations identified differentiated internal responses. Selecting four neurons by formal-region gradients did not reliably beat equally sized random masks, and unrestricted tuning was substantially better. The original Switch contrastive advantage attenuated. Fewer forward rows were needed for overlapping regions, a saving also available through ordinary index caching.

[Prospective protocol](protocol.md) · [Resource supplement](supplement.md) · [Reproduction](reproduction.md) · [Discussion](discussion.pdf)

## 1 · What was tested

**Design.** Sixteen fresh networks, eight seeds per task. Switch chooses bit 1 XOR bit 3 when bit 0 is set, otherwise bit 2. AND–OR accepts either pair of core bits being jointly true. Check both functions by alternate implementations. Four nuisance bits determine a shortcut aligned with truth at probability .94 in training. Two unique serial tags each supply all 16 cores with one observed nuisance assignment per core. Two other tags are withheld until fitting ends. Tags are disjoint across seeds. Core patterns recur.

Train a float64 ReLU network with hidden widths 32 and 16 and 1,121 parameters on the 32 observations for 120 Adam steps at .01. Each paired intervention uses the same checkpoint except the scratch control. Repair for 30 full-batch steps at .003 with equal weight on anchors and corrective examples. All 512 training assignments receive independent synthetic truth. Shift accuracy uses all 512 uniform withheld assignments. Clean weights them by the original alignment law.

**Reasons.** A matching mask is sufficient if all completions preserve the anchor prediction. A prime term is inclusion-minimal. Its disjunction with all other matching prime terms is the complete reason. Under independent binary coordinates a minimal reversal mask specifies a minimal contrastive witness and a clause of the dual description. Exhaustively check each family with a second feasibility-table algorithm. No semantic conclusion comes from a logit alone.

**Units and uncertainty.** Results average networks within each task. Intervals are marginal percentile intervals from 20,000 paired eight-seed resamples. Relapses are training assignments that fail again after an observed correction at five-step checkpoints. Count repeated events, not distinct inputs. Different amounts of correction expose different opportunities to relapse. The screens are exploratory, with many correlated endpoints. The three CNN probes reuse historical development splits.

[Raw outcomes](cells.csv) · [Paired differences](paired.csv) · [Screen definitions](protocol.md)

## 2 · E04 · Does the Switch result replicate?

**Full-set replication first.** For each correct anchor, enumerate all nuisance-only edits that reverse the prediction. Retain every inclusion-minimal witness. Use a random sample without replacement of the same number of verified errors as control. Mean sizes were 55.5 and 36.5. The original LR-04 result was post hoc.

| Shift accuracy | Switch | AND–OR |
|---|---:|---:|
| All minimal witnesses | 71.09% | 83.20% |
| Count-matched errors | 70.07% | 83.08% |
| Gain in points | +1.025 | +0.122 |
| Marginal 95% interval | [0.171, 1.953] | [−1.025, 1.196] |
| Positive seeds | 6/8 | 5/8 |

The direction on Switch persisted with a smaller estimate than the historical +2.70 points. The new Switch interval lies below the two-point threshold. The AND–OR result remains inconclusive.

**Matched small batches.** All parents supported K = 16. Minimum distance ranks all valid witnesses by global edit count. Minimum cardinality filters to the shortest reversals separately at each source before sampling. Inclusion minimality rules out any reversing proper subedit, allowing longer incomparable sets.

| Policy | Switch % | AND–OR % |
|---|---:|---:|
| Uniform verified errors | 68.68 | 80.47 |
| Minimum distance | 67.29 | 82.13 |
| Inclusion minimal | 68.75 | 82.18 |
| Minimum cardinality | 67.97 | 82.03 |
| Gradient boundary | 66.75 | 80.25 |
| Hamming diversity | 70.21 | 81.93 |
| Diversity among minimal | 69.51 | 82.06 |
| Matched label and edit size | 65.84 | 81.79 |

All share the label census, parent outputs, update and batch budgets. One gradient pass supplies the gradient score. Formal enumeration, diversity and sorting have unequal marginal costs. [Selection evidence](design.csv)

## 3 · E04 · Why the comparator matters

| Minimal minus control, points | Switch | AND–OR |
|---|---:|---:|
| Uniform | +0.07 [−1.64, 1.68] | +1.71 [0.27, 3.25] |
| Matched label and size | +2.91 [1.32, 4.44] | +0.39 [−0.15, 0.88] |
| Diversity | −1.46 [−3.69, 0.66] | +0.24 [−1.00, 1.68] |
| Minimum distance | +1.46 [0.10, 2.66] | +0.05 [−0.78, 0.93] |
| Minimum cardinality | +0.78 [−0.05, 1.73] | +0.15 [−0.24, 0.61] |

**Matched size leaves important imbalances.** The Switch matched control samples verified errors by the exact joint label and size quota of the minimal batch. Both average 1.52 edits and a positive fraction of .52. However, the minimal sets cover 14.12 versus 12.62 distinct sources, with mean absolute logits 5.60 versus 7.41. About 66% of control rows were already inclusion-minimal. The matched control also trailed unconstrained uniform search. The observed gain is conditional on this comparison.

**Proximity alone.** The gradient score is absolute logit divided by the input-gradient norm on nuisance coordinates with a 10⁻¹² floor. This is a local continuous approximation. It reached much smaller absolute logits (0.84 on Switch) without superior held-out learning. Nearest and minimum-cardinality controls already selected largely overlapping minimal witnesses. On AND–OR the minimum-cardinality batch shared 14.75 of 16 inputs with inclusion minimality.

**Interpretation.** All candidates have construction-validated labels. The common contrast definition removes semantic invalidity as a difference between arms. Neither design isolates a pure causal effect independent of source diversity, boundary geometry and the computation used to generate candidates. The preregistered generalization criterion failed.

## 4 · E01 · Which units change a reason?

For each parent compute activation means on the correct and incorrect pieces of every matching sufficient term and complete reason. Then set each of the 16 outgoing head coefficients to zero separately. This removes exactly that hidden unit's contribution to the output and permits an exhaustive check of the resulting decisions. The intervention is local to the specified computation. It does not give a neuron a semantic identity.

| Diagnostic | Switch | AND–OR |
|---|---:|---:|
| Mixed sufficient term instances | 654 | 482 |
| Pairs of mixed terms at a common anchor | 1,415 | 1,281 |
| Pairs with different correction profiles | 544 | 589 |
| Single cuts correcting any target error | 101 / 128 | 82 / 128 |
| Of these, cuts also damaging protected behavior | 97 | 82 |
| Cuts helping without protected damage | 4 | 0 |

The correction profile of a term is a 16-bit vector indicating which individual cuts correct at least one of its incorrect members. Pairs can differ because of membership, even if they share internal pathways. A change to an individual decision can affect many overlapping term instances. Counts are descriptive.

**Shared use.** On Switch, 108 of 824 unit–term incidences with a correction also damaged at least one correct member of that very term. On AND–OR the count was 8 of 684. Interference across the entire protected union was much more frequent. The neuron with largest absolute mean activation gap corrected 6.75 and damaged 6.25 union members on average on Switch, and corrected 4.00 while damaging 6.13 on AND–OR.

**A useful counterexample to single-unit selection.** No single cut on AND–OR corrected a targeted error without some protected damage. Multi-unit cuts nevertheless fixed original errors at zero damage over the full domain. The multi-unit objective includes errors outside the target. Section 7 checks the targeted subset separately.

[Aggregated mechanism evidence](diagnostics.csv) · [Ablation implementation](mechanism.py)

## 5 · E02 · Gradient decomposition

For an incoming neuron with input h, preactivation a and downstream logit derivative δ, its per-input BCE gradient is (σ(z)−y)δ times the augmented vector (h,1). The derivative includes the ReLU gate. We retain separate incoming rows, layer blocks and output coefficients. Compare mean gradients for wrong and protected assignments. Check the analytic decomposition against Torch autograd on the full table and error subset.

For a sufficient cube or complete reason containing both correct and incorrect assignments, use the corresponding local pieces. If no local correct member exists, archive a comparison to the protected union and flag zero local support. For contrasts, the local set is the exact minimal reversal endpoints at an anchor. Empty correction groups carry a zero vector. Undefined cosines are kept missing.

| Mean cosine over unions | Switch | AND–OR |
|---|---:|---:|
| First layer | +0.215 | +0.470 |
| Second layer | +0.075 | +0.147 |
| Head | −0.332 | −0.243 |
| Individual incoming rows of second layer | −0.008 | +0.179 |

Within each measured mixed sufficient term, the full gradients had negative inner product. There is a structural reason to be cautious. On a constant-prediction binary region the good and bad labels are opposite. The two output-bias gradients therefore have opposite signs. With nonnegative ReLU features, head-weight gradient products are nonpositive as well. This does not force the sign in hidden layers or identify a special defective circuit.

**Routing rule.** Score a block by ‖g_bad‖/(‖g_good‖+10⁻⁹). Update the four highest scoring second-layer rows, including their biases. Compare to an ordinary mask computed on all errors and correct decisions. These shared 3.50 of four selected units on Switch and 2.88 on AND–OR. The layer-level rule picked the second layer for every parent. These ratios do not bound the impact of finite Adam steps.

## 6 · E03 · Exactly which edits are feasible?

Let E and P denote all original errors and correct assignments on 512 training rows. For edit m, C is the fraction of E now correct and D the fraction of P now incorrect. An edit is dominated when another has at least its C, at most its D and one strict improvement.

For each bit mask m, hold hidden activations fixed and evaluate bias plus the 16 contributions whose mask bits are zero. Exhausting all 2¹⁶ masks gives the exact attainable count pairs for this finite intervention family and specified float64 arithmetic. In order of increasing damage, keep only strict records in correction. Every discarded point has an earlier or same-damage dominator. Every retained point strictly exceeds all corrections at lower damage. This proves completeness of the discrete frontier.

| Allowed D | Switch best C | AND–OR best C |
|---|---:|---:|
| 0% | 3.57% | 3.53% |
| 0.5% | 5.19% | 5.98% |
| 1% | 7.30% | 7.21% |
| 2% | 8.97% | 10.86% |
| 5% | 14.76% | 21.75% |

Numbers average per-network optima, with allowed damaged counts rounded down. Ties prefer less damage, fewer silenced units and lower mask index. An independent matrix implementation agreed on all count pairs. The selected 80 networks were instantiated and replayed. The smallest absolute enumerated logit was about 6.36 × 10⁻⁸.

**Scope matters.** At zero damage the selected edits fixed 3–11 training errors on Switch and 1–13 on AND–OR. They damaged an average 2.375 withheld decisions per task. LR-04 used other parents and a different update family. These witnesses cannot prove feasibility for those earlier networks. The 541 nondominated ablation points and 108 observed points across tested edits are stored separately. Only the first envelope is exhaustive.

[Full frontier table](frontiers.csv) · [Cap checkpoints and rates](cells.csv)

## 7 · A two-neuron counterexample

**Post hoc cross-check of the prespecified zero-damage solutions.** Among all 16 singleton cuts, ask for one that fixes any originally wrong member of the complete-region union while preserving every initially correct union member. Then take the already chosen zero-damage solution and count its fixes inside that same union. This second intervention obeys an even stronger preservation condition over all 512 rows.

On **14 of 16 parents** no singleton met this target, yet a combination did. There were seven such cases per task. Seed 10101 admitted a successful singleton. Seed 10112 had a selected joint edit that fixed one error outside the target and none inside. We do not claim that every combination fails there.

**Switch seed 10108.** Number hidden units from zero. Removing a unit sets its outgoing weight to zero. Mask 513 removes units 0 and 9. Their original outgoing weights were about −0.3991 and +0.5696.

| Cut | Target fixed | Protected lost | All fixed | All lost |
|---|---:|---:|---:|---:|
| Unit 0 | 1 | 2 | 2 | 3 |
| Unit 9 | 2 | 4 | 3 | 4 |
| Both | 2 | 0 | 3 | 0 |

The joint edit corrected target assignments 103787 and 103905. For activations h₀ and h₉, the logit change is approximately 0.3991 h₀ − 0.5696 h₉. The two effects add at the logit level. Opposite signs allow cancellation. Thresholded damage counts need not add. This is a counterexample to inferring infeasibility from individual ablations, not evidence of nonlinear synergy in the head itself.

These cuts were found by exhaustive truth-guided enumeration. Formal reasons specified the subsets used to check them. We did not show that explanations located these masks more efficiently than direct search. The 14/16 frequency is exploratory and does not estimate prevalence in natural networks.

[Every mask and target assignment](witnesses.csv) · [Recheck](witnesses.py)

## 8 · E05 · Can we change fewer parameters?

Each internal method gets exactly the same parent errors. C and D use the training domain. Shift uses disjoint withheld tags. Each cell gives Switch / AND–OR.

| Intervention | Shift % | C % | D % |
|---|---:|---:|---:|
| Head only | 63.35 / 76.51 | 0.77 / 3.95 | 0.31 / 0.71 |
| Diagnosed layer | 64.01 / 76.25 | 16.57 / 25.45 | 7.99 / 6.73 |
| Targeted four | 63.87 / 76.88 | 8.70 / 16.90 | 3.70 / 3.86 |
| Random four | 63.55 / 76.42 | 5.51 / 11.13 | 1.73 / 2.33 |
| Ordinary gradient four | 64.06 / 76.34 | 10.92 / 20.30 | 4.48 / 5.27 |
| Random directions | 63.23 / 76.17 | 0.38 / 0.52 | 0.15 / 0.10 |
| Full fine-tuning | 71.88 / 83.25 | 39.87 / 43.15 | 9.17 / 2.79 |
| Nonformal projection | 70.46 / 84.16 | 22.40 / 41.01 | 0.75 / 0.82 |
| Rank two | 70.83 / 82.74 | 37.44 / 41.28 | 9.68 / 2.89 |
| Expand by four | 72.00 / 83.45 | 40.27 / 42.99 | 9.17 / 2.88 |
| From initialization | 61.50 / 71.61 | 69.37 / 84.83 | 40.24 / 31.70 |

Target minus random mask was +0.32 [−0.71, 1.34] and +0.46 [−0.39, 1.34]. Both allow 132 incoming coordinates. Dead or inactive units leave some unchanged. Actual mean changes were 109.75 and 107.50 for target versus 74.75 and 77.75 for random. Random directions used the random mask and matched every target step norm. This comparison controls update size separately.

## 9 · Interpreting the optimizer controls

**Projection.** For full Adam proposal d and mean originally correct BCE gradient g, subtract g times max(0,d·g)/max(10⁻¹⁸,g·g). This uses no explanations. It activated on 226/240 and 233/240 steps. Mean recurrence counts fell from 11.88 to 2.12 and 13.50 to 1.38 relative to full tuning. On Switch correction fell by 17.47 points. On AND–OR projection nearly retained correction and reduced damage. A local direction constraint does not certify preservation after finite steps.

**Capacity.** Low-rank repair truncates cumulative matrix changes to rank two at each update and freezes biases. Expansion adds four second-hidden units with random incoming rows and zero initial outgoing contribution. Full tuning and expansion gave similar results. A 30-step restart from untrained parameters is a matched-update diagnostic, not a fully converged baseline. Optimizing the head alone barely improved behavior within this budget. This does not prove the representation lacks a feasible separating head.

**Stability and coverage.** Targeted training showed zero recorded relapses on both tasks versus 0 and 0.125 for the random mask. The latter difference is one event across eight parents. It met the task-specific stability rule on AND–OR only. Target attained 2.88 and 9.75 entirely correct original complete regions out of 32, versus 2.88 and 10.25 for full tuning. Relapse counts are coarse samples, with unequal opportunity to relapse. Static ablations have no optimization path and their zero placeholders should not enter stability comparisons.

**Location versus evidence.** Updating the diagnosed units increased correction relative to randomly chosen units but also increased damage by 1.97 and 1.53 points. The ordinary gradient ranking made largely similar choices. No evidence here supports the diagnosed mask as a precise replacement for full tuning. No claim is made about deeper architectures, better parameterizations or global weight optimization.

[All operating points](means.csv) · [Update implementations](train.py)

## 10 · E06 · Compression and supervision

A mask fixing k of n independent binary coordinates describes 2^(n−k) assignments at a fixed tag. On 20 bits with k = 3 the count is 131,072. This counts classifier commitments. It does not establish task labels. For eight variable bits we encode each matching term by a byte and store 33 two-byte anchor offsets. Anchor identities are shared side information.

| Mean per parent | Switch | AND–OR |
|---|---:|---:|
| Term mask payload, bytes | 174 | 220 |
| Packed 256-bit membership payload, bytes | 3,526 | 4,994 |
| Explicit member indices and offsets, bytes | 5,946 | 7,263 |
| Membership occurrences | 2,722 | 3,289 |
| Unique rows | 482 | 482 |

Reconstruct every mask and check volume and membership. Evaluate occurrence-average BCE by repeated forward passes or a unique table followed by the original occurrence gather. With identical parameter-independent multiplicities, summing the same row gradients gives the same mathematical derivative. The initial screen included 512 extraction rows for both approaches. Deduplicated row cost averaged 30.8% and 26.3% of the explicit cost. The screen passed against repeated evaluation.

**Supplement after outcomes.** Five Adam steps, counting 512 rows for extraction and 512 for final verification. Explicit versus deduplicated rows averaged 14,631.5 vs 3,431.5 and 17,466.5 vs 3,435.9. All final training decisions agreed. Maximum parameter discrepancy was below 7 × 10⁻¹⁶. Ordinary index caching obtains exactly the same forward count. Mask encoding saves storage. The computational result does not establish an advantage over a competent cached baseline. Neither route saved optimizer steps, independent labels or solver calls. The finite algorithms issued no SAT queries.

Payload counts exclude file headers and the shared domain. The archive retains redundant evidence for auditing. These are measured classifier-row reductions, not a timing or memory-use guarantee.

[Paired multi-step checks](compressed.csv) · [Supplementary design](supplement.md)

## 11 · Can sixteen labels replace thirty-two?

The primary comparisons all use the same semantic census. They cannot answer the label-efficiency question. The separate post hoc experiment uses only anchor labels and purchased training rows. Order queries without unobserved labels using LR-04 coverage of exact minimal reversals, uniform sampling, Hamming diversity or absolute-margin uncertainty. Each budget starts from the original parent with 30 updates. Do not propagate an anchor label to a neighbor. Audit C and D afterwards on all training assignments.

| Acquisition | C % | D % | Shift % |
|---|---:|---:|---:|
| Contrast 16 | 17.52 / 22.37 | 4.69 / 2.07 | 66.16 / 79.47 |
| Contrast 32 | 22.32 / 29.13 | 3.88 / 1.61 | 67.94 / 81.57 |
| Uniform 16 | 23.72 / 24.44 | 5.80 / 2.14 | 68.14 / 78.86 |
| Uniform 32 | 24.68 / 29.73 | 4.48 / 2.93 | 68.90 / 81.03 |
| Diversity 16 | 28.15 / 27.06 | 9.03 / 3.33 | 67.53 / 79.52 |
| Diversity 32 | 32.38 / 32.68 | 8.62 / 3.03 | 69.26 / 81.20 |
| Margin 16 | 14.95 / 22.26 | 1.94 / 1.30 | 66.43 / 80.18 |
| Margin 32 | 18.18 / 22.17 | 1.51 / 0.19 | 67.65 / 80.91 |

Switch / AND–OR. At half the additional labels, contrast did not match the correction of 32 uniform or diverse queries on either task. It also failed to match the preservation of margin selection. The primary label screen remains untested. This later comparison failed its descriptive criterion.

The generator could supply semantic equivalences to any policy knowing the nuisance coordinates. Charging for independent rows deliberately withholds that capability. No sample-complexity bound follows.

[Per-parent limited supervision](limited.csv)

## 12 · Returning to CNNs

Use archived CNNs for seeds 11, 23 and 37. Select the first 64 repair and 96 development sources within their original partitions. All come from training files. MNIST has three padding codes varying independently. RGB transformations gray any subset of three 4×4 peripheral squares. Code zero is the contrast anchor. Enumerate all eight variants. A witness must minimally change the prediction of a correctly classified anchor. For RGB, retaining the source label is an assumption. No physical background or invariant meaning is certified.

Remove each of 64 final feature blocks separately. Score witness corrections minus damage, each normalized by its eligible count. Select eight MNIST dense units or eight RGB spatial channels. Optimize only outgoing head columns on identical variant labels for 30 steps. Compare selection by ordinary errors, random blocks and all columns. Biases are fixed. The intervention is on head connections, not the convolutional feature extractor.

| Development, natural / all codes correct % | MNIST | Pet | Waterbirds |
|---|---:|---:|---:|
| Parent | 72.57 / 54.17 | 77.78 / 72.57 | 90.63 / 88.89 |
| Witness-guided | 73.26 / 57.29 | 77.08 / 72.92 | 88.89 / 86.81 |
| Ordinary errors | 75.00 / 56.60 | 78.47 / 75.00 | 88.89 / 87.15 |
| Random eight | 74.65 / 56.94 | 77.43 / 73.96 | 89.24 / 87.50 |
| All columns | 76.04 / 60.42 | 75.69 / 71.53 | 86.11 / 83.33 |

Repair witness counts were 24, 26, 9 on MNIST, 3, 1, 4 on Pet and 2, 0, 0 on Waterbirds. With zero witnesses only damage drives the score. The Waterbirds development groups contained 63, 1, 4 and 28 sources. Worst-group accuracy was zero throughout. It cannot establish a change in background dependence. RGB checkpoints share sources. Historical development reuse and the small sample make these descriptive probes.

[Image results](images.csv) · [Finite intervention code](vision.py)

## 13 · Decision

| Dimension | Disposition across both tasks |
|---|---|
| Generalization | Failed. Inclusion minimality did not beat all three required controls. |
| Label efficiency | Untested in primary design. Supplement failed. |
| Stability | Failed replication. One fewer event on AND–OR, tie on Switch. |
| Repair precision | Failed. Targeted masks increased damage. |
| Computational efficiency | Passed versus repeated rows. Generic caching matched it. |
| Verified coverage | Failed. No increase over full tuning under the damage guard. |
| Parameter efficiency | Failed. Smaller masks lost over six accuracy points to full tuning. |

**Established.** The ablation frontier gives a checkable limit for a specific intervention class. Combined edits can meet a preservation requirement that every singleton fails. A gradient or activation score alone does not establish that a proposed edit will work. Complete-reason masks encode overlapping decision regions compactly.

**Unresolved.** We do not know how to find those combinations efficiently in wide networks, whether explanations improve that search over direct enumeration or sensitivity analysis, or how to preserve the same guarantees beyond the measured inputs. The constructive two-unit example is a useful diagnostic case. It does not establish an original mathematical method.

**Recommendation.** Close LR-05 without scaling up the tested neuron ranker. Preserve the case studies and the exhaustive frontier as a benchmark for future methods. The strongest bounded result is the distinction between an attainable edit and the edits found by individual-neuron ranking. No paper claiming that formal reasoning improves neural repair generally is justified. No additional campaign, public release, external API use or official evaluation has been initiated.

[Registered screens](screens.csv) · [Execution ledger and limitations](reproduction.md) · [Artifact hashes](raw.sha256)
