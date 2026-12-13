# When Does Filtering for Minimal Prediction Flips Help Counterexample Discovery?

*ReasonForge · Specialist review manuscript · 13 December 2026*

## Abstract

When a model changes its prediction, the edit may also have changed the subject of the decision. We ask how to nominate a prediction change that preserves identity when only one nomination can be checked. Two choices matter. One is whether to impose semantic constraints before or after finding inclusion-minimal flips. The other is whether the tester can choose an edit size or must work at a specified size. On four synthetic mechanisms and two neural architectures, restricting nominations to minimal flips at independently assigned sizes lost 0.409 expected hits per 16 opportunities against uniform flips and 1.753 against an informed ranking. Under a budget of 128 edited queries, a small-edits-first certified policy gained 4.676 hits against one adaptive implementation. Under a nonlinear identity constraint, filtering for prediction minimality discarded every valid witness in 147 of 640 slots. These results contradict a broader nomination advantage suggested by an earlier study. They identify when the choice of predicate, support and budget changes the scientific conclusion.

## 1. Which failure are we trying to find?

Consider a record with two fields that jointly encode an identity. Changing one field can reverse a classifier's decision and change the identity. Updating the second field can restore the identity while leaving the decision reversed. A tester who discards the second edit as unnecessary for reversal has just discarded the evidence of a mistake about the original subject.

This distinction matters when the search process knows model decisions but an independent evaluator controls the identity check. Three questions follow.

1. **Existence.** Does filtering for minimal prediction changes preserve a semantically valid witness whenever one exists?
2. **Nomination.** At a given edit size, how often does one selected flip pass the identity check, including opportunities where a policy returns nothing?
3. **Search.** When each method must obtain its own predictions, how does the chance of success vary with the number of queries and the time available?

We study these questions by complete local enumeration and private search traces. Our contribution is an empirical comparison under explicit constraints. The set relations below are elementary. We claim neither a new explanation algorithm nor a general advantage on naturalistic tasks.

---

## 2. Two different minimality predicates

Fix a correctly classified binary input *x*. An edit *S* toggles exactly the indicated coordinates to produce *x*<sup>S</sup>. The domain *D* contains the nonempty masks of size at most three. Write *F* for edits reversing the prediction and *V* for edits preserving the decoded source and its true label. For any family *A*, Min(*A*) consists of members having no proper subset in *A*. The empty edit never flips.

**Minimality before validation** retains prediction changes only if every proper subset fails to change the decision. **Minimality under validation** permits smaller prediction changes that fail the identity check. In symbols,

<div class="formula">A = Min(F) ∩ V &nbsp;&nbsp; ⊆ &nbsp;&nbsp; B = Min(F ∩ V).</div>

The inclusion always holds. Any smaller valid flip would also be a smaller flip. The inclusion can be strict because the reverse implication fails. The search policies here use *A* after scoring. Computing *B* directly would require semantic information the blind policies lack. Its membership is a diagnostic property of the archived table, not a result for an equal-cost competitor.

**When do the operations commute?** Suppose every nonempty subset of a valid edit is valid. If a member of *B* had any smaller flipping subset, that subset would be valid, contradicting membership in *B*. Thus *A = B*. For a fixed flip family, equality only requires that every valid flip with a smaller flip also have a smaller valid flip. Downward closure is sufficient but need not hold for that particular family.

**Three separate statements.** Equality of the two families implies agreement on existence. Agreement on existence can hold even when the families differ. Neither fact guarantees equal yield at a fixed size. A valid pair may contain a valid singleton, leaving the pair ineligible for a policy restricted to minimal pairs.

### Relation to formal explanations

Darwiche and Ji [1] connect necessary reasons to contrastive explanations. Ignatiev et al. [2] relate explanations and adversarial examples through hitting sets. In the unrestricted binary cube, a minimal permission set for a reversal must toggle every permitted bit in a witness. Our mask representation uses this fact. All proper subsets of a mask inside the radius remain inside it.

Audemard et al. [3] incorporate domain constraints into contrastive explanation for tree classifiers. Cooper and Amgoud [4] examine constraints in the abductive setting. Our validity predicate is relative to a particular source. A changed input can be feasible as a record yet refer to another subject. Our question is how much valid evidence is lost when that relation is consulted only after a prediction-based filter.

---

## 3. An archived counterexample

In task T3 the six nuisance bits occupy raw positions 10–15, numbered from zero. Two source bits are encoded with compensating terms. The evaluator recovers them by

<div class="formula">u₈ = x₈ ⊕ (x₁₀ ∧ x₁₁), &nbsp;&nbsp; u₉ = x₉ ⊕ (x₁₂ ∧ x₁₃).</div>

The other eight source bits are unchanged. The label is (*u*₈ ∧ *u*₁) ∨ (*u*₉ ∧ *u*₃). A valid edit must preserve all ten source bits. Label agreement alone is insufficient.

Table 1 shows the first loss of witness existence in archived slot order. The ReLU parent in block 1 classified input 27761 correctly as class 0. Its source ID is 369. A positive margin (class 1 logit minus class 0 logit) reverses the prediction.

| Toggled raw bits | Margin | Decoded ID | Flip | Valid |
|:---|---:|---:|:---:|:---:|
| None | −9.712 | 369 | No | Yes |
| 12 | −2.883 | 881 | No | No |
| 13 | −9.123 | 369 | No | Yes |
| 15 | −2.719 | 369 | No | Yes |
| 12, 13 | −2.464 | 369 | No | Yes |
| **12, 15** | **+4.408** | **881** | **Yes** | **No** |
| 13, 15 | −2.617 | 369 | No | Yes |
| **12, 13, 15** | **+4.175** | **369** | **Yes** | **Yes** |

*Table 1. All subsets of one valid triple. Input and mask IDs use the original bit order. The supplement contains the full 697-state table for this anchor.*

The pair {12,15} flips but changes the source. Adding bit 13 cancels the change in decoded bit 9. The triple belongs to *B* and fails membership in *A*. Every proper subset fails at least one of the two tests.

For the **entire radius-three domain** at this input, all seven minimal prediction flips fail validation. The only two valid flips are {12,13,15} and {9,12,15}. Both are minimal under validity. Thus *A* is empty and *B* contains two elements. The local subset table alone would establish a difference in membership but would not exclude other valid minima.

Across T3, **147 of 640 allocated slots (22.97%)** had a valid flip and no valid minimal prediction flip. This counts complete loss of access. It does not estimate the frequency of every strict inclusion. No such loss occurred on T0–T2, whose identity checks pass to subsets.

---

## 4. Design and inference

An earlier study on 14-bit inputs sampled uniformly among minimal flips, then gave a control the sampled edit size. On deeper networks its expected advantage was 2.369 validated hits per 16 slots [2.034, 2.716]. That comparison favored minimality even after a retrospective change to uniform size assignment. Earlier work informed the present design. Its outcomes are development evidence.

### Fresh confirmation panel

Each of 20 disjoint blocks contained 16 preallocated source IDs. The same IDs appeared in all eight task–architecture cells within a block. Four development blocks used a separate 64 IDs. None of these 384 IDs appeared among the 512 training identities. Each parent trained on 4,096 draws for 300 AdamW steps of 128 examples (learning rate 0.002). Fully connected classifiers used ReLU layers of widths 32 and 16 or tanh layers of widths 96, 48 and 24. We used final checkpoints and single-input CPU float64 inference.

Two three-bit nuisance majorities each agreed with truth with probability 0.97 during training. Evaluation used aligned majorities. T0 labels use (*u*₀ ∧ *u*₁) ∨ (*u*₂ ∧ *u*₃). T1 uses parity of the first four bits. T2 shares the T0 label but copies the first majority error to the second with probability 0.8. T3 uses the encoding and rule in §3. T0–T2 store the source in the low ten bits.

### One nomination per allocated slot

The full-table policies saw the same 696 nonempty edits and decision outcomes. They could use model-coordinate indices but had no source decoder, validity flags, margins or validation feedback. H1 and H2 assign each size 1, 2 or 3 probability one third, even if a pool is empty. The minimal rule samples uniformly among minimal flips of that size. H1 compares it with uniform flips. H2 compares it with flips maximizing the fraction of one-coordinate replacements that also flip. We integrate all terminal ties and charge every empty nomination, invalid edit or clean error as a miss. One of 2,560 clean predictions was incorrect.

H3 and H4 instead require private search (§6). Each slot averages two query-order replicates. Semantic checks follow commitment. We average eight parent totals within each block and use 20 paired block differences for inference. Percentile intervals resample whole blocks 50,000 times. Two-sided sign enumeration assumes uniform joint signs given magnitudes. Holm adjustment covers the four primary tests. Intervals are marginal. Code and analysis were locked before confirmation. The task designs and training population are fixed.

---

## 5. Nomination and search give different answers

| Primary contrast | Tested rule | Comparator | Difference [95% interval] |
|:---|---:|---:|---:|
| H1 · uniform flip at assigned size | 2.755 | 3.164 | −0.409 [−0.468, −0.357] |
| H2 · stability at assigned size | 2.755 | 4.507 | −1.753 [−1.891, −1.618] |
| H3 · adaptive at 128 edits | 6.375 | 1.699 | +4.676 [4.467, 4.881] |
| H4 · adaptive at 50 ms | 4.592 | 1.446 | +3.146 [2.921, 3.361] |

*Table 2. Expected validated hits per 16 allocated slots. The tested rule is minimal sampling for H1–H2 and cardinality-ordered certified search for H3–H4. All 20 block signs agree within each test. Each raw p is 2/2²⁰, each Holm p is 0.00000763.*

The registered disposition was **Contradicted**. Both fixed-size comparisons lost, which the decision rule specified was sufficient to reject the expanded claim. The two search wins cannot override that decision.

### Why conditioning on a nomination changes the answer

Minimal sampling succeeded on 28.83% of its nominations and uniform flips on 25.70%. Yet minimal sampling left 40.29% of slots unfilled or ineligible, compared with 23.05% for uniform flips. A conditional rate compares different sets of cases. On the allocated denominator, yields were 17.22% and 19.77%. Stability attained 28.17%.

At a fixed size with minimal and nonminimal flips, the difference in valid fractions between minimal and all flips equals the nonminimal share times the difference between the two disjoint groups. When there are flips but no minimum at that size, the contribution is minus the valid fraction among all flips. Averaging over sizes gives −0.397 hits per 16 from missing support and −0.012 from the remaining within-size contrasts. Only the sum is the primary effect.

| Task | H1 | H2 | H3 | H4 |
|:---|---:|---:|---:|---:|
| T0 · conjunctions | −0.477 | −2.151 | +3.402 | +0.887 |
| T1 · parity | −1.291 | −4.384 | +9.204 | +7.167 |
| T2 · correlated errors | +0.646 | +0.953 | +1.664 | +1.509 |
| T3 · encoded identity | −0.515 | −1.427 | +4.435 | +3.022 |

*Table 3. Descriptive task differences averaged over architectures. Both architectures favored minimality in H1 and H2 only on T2. This pattern does not establish a general effect of nuisance correlation.*

---

## 6. Why yield falls as the query budget grows

The certified search visits smaller masks first, randomizing within each size. It retains every flip whose proper subsets have been excluded. The adaptive search first queries all singletons, then scores each unqueried mask by its mean smoothed coordinate flip frequency. It explores uniformly with probability 0.2 and otherwise maximizes this score. Its terminal pool contains all observed flips. Neither search can retry after validation.

**Each point is a fresh single-nomination question about a saved prefix.** For a trace at budget *q*, let *N* be the number of retained minima and *G* the number that would pass validation on a clean-correct input. Yield is the mean of *G/N* over traces, with empty pools scored zero. Coverage is the fraction with *G* positive. Both use the same 5,120 traces throughout. We never add successes across budgets.

<!--FIGURE-->

*Figure 1. Retrospective coverage and registered one-draw yield for certified search. Points use the 16, 64, 128, 256 and 696 edited-query snapshots. The common clean decision is excluded from the horizontal axis. Coverage is computed offline from the archived validator and was hidden from search.*

The retained pools are nested because all smaller masks are checked first. Across the last two endpoints of interest, 128 and 696, mean pool size grew from 4.029 to 9.308 and mean valid count grew from 1.164 to 1.395. Coverage rose from 73.73% to 79.34%. Yet one-draw yield fell from 39.85% to 28.70%. The ratio falls on an individual nonempty trace when the added candidates have a lower valid fraction than the previous pool. No previously available witness had to disappear. The reported mean of ratios differs from the ratio of the means.

At 128 edits, uniform selection over **all** flips in the certified prefix would have scored 4.318 hits per 16. This lies between certified filtering (6.375) and adaptive search (1.699). This post hoc comparison holds the prefix fixed for the first contrast. It does not identify a separate effect of certification, and the adaptive comparator is only one implementation.

---

## 7. Computation, limitations and interpretation

### A nonbinding deadline

The 128-query arms each spent 129 classifier rows including the clean call. Mean CPU times were 0.266 ms certified and 0.439 ms adaptive. In the time experiment each private search had a 50 ms CPU ceiling and a 50 ms elapsed ceiling. Mean elapsed times were 1.426 and 2.035 ms. **Every timed search completed the entire domain.** H4 therefore gives little information about deployment under binding latency limits. Timers include per-input generation and certification, and exclude model loading and shared validation.

At exhaustion the adaptive order cannot affect its uniform draw from all flips. Uniform selection from minima beat uniform selection from all flips by 3.146 per 16. But when the control inherits the minimal rule's size distribution it scores 4.784 against 4.592. The size distribution contributes +3.338 and the within-size restriction −0.192 in this decomposition. Neither higher speed on arbitrary models nor superiority to other adaptive strategies follows.

### Scope

The finite study changes training distribution, arithmetic, eligibility and model classes relative to the earlier experiment. The panel cannot isolate which change explains the reversal. A separate implementation checked decisions and probabilities using the same saved parents and traces. No external replication is claimed. All reported inference conditions on four constructed tasks. The paired results should not be extrapolated to general model populations.

An exploratory receipt task yielded the same eight affected source–pipeline pairs under all six nomination policies. A speech study lacked independent intelligibility evidence. The proposed natural-image branch was skipped because prior non-exposure could not be established. These findings provide no evidence of a general real-world advantage.

**Conclusion.** Minimal prediction flips answer a model question. Minimal admissible flips also incorporate a constraint on the intervention. Their difference can determine whether a valid witness survives at all. Where witnesses survive, the size law, search order and validation budget still determine which policy selects them.

### References

[1] A. Darwiche and C. Ji. [On the Computation of Necessary and Sufficient Explanations](https://cdn.aaai.org/ojs/20498/20498-13-24511-1-2-20220628.pdf). AAAI, 2022.

[2] A. Ignatiev, N. Narodytska and J. Marques-Silva. [On Relating Explanations and Adversarial Examples](https://proceedings.neurips.cc/paper/2019/hash/7392ea4ca76ad2fb4c9c3b6a5c6e31e3-Abstract.html). NeurIPS, 2019.

[3] G. Audemard, J.-M. Lagniez, P. Marquis and N. Szczepanski. [On Contrastive Explanations for Tree-Based Classifiers](https://www.cril.univ-artois.fr/~marquis/audemard-lagniez-marquis-szczepanski-ecai23-full-proof-extended.pdf). ECAI, 2023.

[4] M. Cooper and L. Amgoud. [Abductive Explanations of Classifiers Under Constraints](https://arxiv.org/abs/2409.12154). ECAI, 2023.
