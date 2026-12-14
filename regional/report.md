# Targeted decision function repair

**ReasonForge · LR-04 · 13 December 2026**

**A logical region specifies an auditable repair target. Its membership did not reliably select better training examples than an equal number of verified errors.** On two finite tasks, training on every distinct error inside the region union reached 91.33% and 98.91%. Count-matched random error sets reached 91.45% and 99.22%. Those last comparisons are post hoc.

![Ten rounds and limited label acquisition](trajectory.png)

**Stability came at a price.** Projection, replay, a preservation penalty and a regression cap together sharply reduced recurring errors, while correcting fewer original failures. Strict rejection alone stalled. With limited labels, contrastive queries found many failures but did not consistently outperform Hamming diversity.

Neither registered screen passed. This pilot separates behavior, semantic diagnosis, learning and verification. It does not establish universal superiority of a particular explanation or optimizer.

[Protocol](protocol.md) · [Reproduction](reproduction.md) · [Paired estimates](paired.csv) · [Discussion](discussion.pdf)

## 1 · What is being repaired?

For a fixed serial tag, let R be a sufficient cube or the union of all matching prime cubes at an anchor. The parent predicts the same class on R. Let K be the independently labeled subset and T its label map. Define

- Good = R ∩ K ∩ {parent = T}.
- Bad = R ∩ K ∩ {parent ≠ T}.
- Unknown = R ∖ K.

These three disjoint subsets exhaust R by excluded middle on K. For a new classifier, preserving the parent on Good and matching T on Bad is necessary and sufficient for correctness on R ∩ K. It says nothing about Unknown. Two label functions agreeing on K but disagreeing at an unobserved point produce identical parent explanations. Without a separate semantic assumption no inspection of those explanations can decide between them.

For f = G ∨ S, T = G, R = G ∨ S, the good fragment is G, the bad fragment is ¬G ∧ S. Withhold the label of (0,1) and the bad fragment instead becomes unknown. The four assignments and this masking operation are regression tests.

**Measured decomposition.** Each parent has 32 anchors. Enumerate 256 non-tag assignments for each. The full training domain contains 512 assignments across two fixed tags. A second enumeration checks all sufficient masks and minimal reversals. Mean counts below deduplicate inputs across anchors within each parent except in the last column.

| Task | Good union | Bad union | Errors outside | Correct outside | Nonempty bad fragments |
|---|---:|---:|---:|---:|---:|
| Switch | 293.6 | 183.2 | 17.2 | 18.0 | 29.4 |
| AND–OR | 373.8 | 101.6 | 21.0 | 15.6 | 19.2 |

The census contains 56,224 region records covering 1,437 sufficient terms and 320 complete reasons under initial, full and 30 partial observation plans. Overlap across fragments is intentional. A closed bad fragment can coexist with new errors elsewhere in the original region.

[All fragment counts](census.csv) · [Set operations](regions.py)

## 2 · Evidence and comparison contract

**Before new fits.** Replayed LR-03 predictions at six checkpoints for 448 trajectories. The event counts reproduced exactly. At transition t, the risk set consists of inputs correct at t that had previously failed. Count a recurrence if wrong at t+1. An input can recur multiple times. The pooled rate divides events by all eligible input-transitions.

| LR-03 method | Events | Distinct inputs | Rate |
|---|---:|---:|---:|
| Static | 22.56 | 22.33 | 2.65% |
| Fresh | 71.95 | 66.55 | 8.68% |
| Reason-guided | 108.67 | 94.55 | 12.94% |

The 4.82-fold event ratio compares transition counts. Net accuracy change equals corrections minus first failures minus recurrences, divided by domain size. Different policies create different opportunities to regress.

**New study.** Five paired parents per task. Switch uses bit 1 XOR bit 3 if bit 0 is set and bit 2 otherwise. AND–OR uses (bit 0 AND bit 1) OR (bit 2 AND bit 3). Four nuisance bits determine a core-conditioned shortcut. Training alignment probability is .94. Two training tags and two disjoint withheld tags per parent, all core patterns recur. New tags across blocks. Clean uses the original law, shift is uniform over the 512 withheld assignments. Worst group minimizes accuracy by truth and shortcut. Full evidence permits the other 480 training labels. Limited acquisition has a separate observation contract.

ReLU networks 32/16 trained for 120 Adam updates at .01. Repair starts from the identical parent, 12 updates per cycle at .003, inherited weights and fresh optimizer unless specified. Positive logits mean class one. Finite float64 results are replayed with NumPy. Unsupported domains are outside these claims.

**Statistics.** Pair within seed, then resample five seeds within each task 20,000 times. Marginal percentile intervals in points are descriptive. Inputs, overlapping regions and rounds do not supply independent replicates. No multiplicity-controlled discovery claim. Both tasks and all methods were fixed before outcomes. The second task is replication under another rule from the same benchmark family.

[LR-03 transition replay](history.csv) · [Full LR-04 measurements](cells.csv)

## 3 · Whole regions versus points

All methods mix mean anchor BCE and the correction loss equally. Static repeats 32 parent errors. Fresh resamples up to 32 current errors with random fillers. Flat uses mean BCE on the entire deduplicated bad union. Region uses the average of maximum BCE in each nonempty original bad fragment. Thus flat and region use identical targeted rows but different weighting and within-fragment competition. Neither includes errors outside the union in its correction term.

| Ten rounds | Switch shift | AND–OR shift | Switch events | AND–OR events |
|---|---:|---:|---:|---:|
| Parent | 60.66 | 75.63 | — | — |
| Static | 83.09 | 97.27 | 24.4 | 10.6 |
| Fresh | 71.52 | 74.22 | 778.8 | 730.6 |
| Flat | 91.33 | 98.91 | 26.2 | 13.2 |
| Region | 77.46 | 95.70 | 53.6 | 25.2 |
| Continuous region | 68.40 | 84.41 | 48.8 | 19.8 |

Region minus flat was −13.87 [−21.25, −6.25] and −3.20 [−5.94, −0.47]. Region had more recurrences than flat on average. The registered two-point advantage over both flat and fresh with better stability and clean tolerance failed. Static and fresh had fewer target slots than flat. Changing targets every round caused severe oscillation under this recipe. LR-03 used a different batch construction and schedule.

**Count-matched diagnostic, added after outcomes.** Draw without replacement from all parent errors, hold fixed, and match the flat count per parent. Random errors achieved 91.45% and 99.22%. Flat minus matched was −0.12 [−1.48, +1.41] and −0.31 [−1.29, +0.35]. The comparison does not prove equivalence. Large sets overlap substantially. No evidence here isolates an advantage for where the union drew the errors.

[Matched control](matched.md) · [Per-seed results](matched.csv) · [Stability](stability.csv)

## 4 · Repair without forgetting

For each proposed 12-step change, hard checks all originally Good inputs at scales 1, ½, ¼, ⅛, 1/16, 1/32 and 0. Accept the largest tested scale losing zero protected inputs. Budget permits floor(0.02 × protected count). The previous accepted endpoint is feasible by induction, including scale zero. This guarantees the specified finite bound at accepted checkpoints only.

Soft adds 0.2 mean hinge on Good. Project removes the component of each Adam step d increasing protected BCE to first order, subtracting max(0,d·g)g/max(10⁻¹⁸,g·g) for gradient g. Replay adds 0.5 mean BCE on all previously wrong and currently correct training rows. Combined uses those three mechanisms and the 2% acceptance cap. All start from the region objective.

| Variant | Switch accuracy | AND–OR accuracy | Lost Good¹ | Events¹ |
|---|---:|---:|---:|---:|
| Hard | 60.59 | 75.55 | 0 / 0 | 0 / 0 |
| Budget | 60.78 | 77.30 | 5.2 / 6.0 | 0 / 0.2 |
| Soft | 82.77 | 96.45 | 20.4 / 1.0 | 50.4 / 18.0 |
| Project | 82.15 | 95.39 | 0.4 / 0.4 | 5.8 / 1.2 |
| Replay | 82.62 | 96.60 | 35.8 / 2.6 | 28.6 / 10.2 |
| Combined | 83.52 | 96.45 | 0 / 0 | 3.6 / 0.6 |

¹ Switch / AND–OR. Lost Good is terminal training-domain loss. Events are cumulative held-out recurrences.

Hard accepted zero movement in 95/100 rounds and corrected only 0.2 targeted inputs on average per task. Budget stalled in 80/100 rounds. This is a failure of the tested update directions and finite line search. It does not establish infeasibility of repair. Combined accepted full proposals every round, so its cap did not cause the observed stability. Projection activated in 1,077/1,200 combined steps.

## 5 · What stability cost

**At round ten**, flat corrected 177.2/183.2 targeted errors on Switch. Combined corrected 112.0. On AND–OR the corresponding counts were 101.6/101.6 and 89.4/101.6. Combined lost zero protected decisions at the endpoint but still lost 1.2 and 0.2 correct assignments outside the protected union.

| Endpoint check | Switch flat | Switch combined | AND–OR flat | AND–OR combined |
|---|---:|---:|---:|---:|
| Entire bad fragments fixed | 22.2 | 11.2 | 19.2 | 15.2 |
| Entire original regions correct | 11.6 | 13.8 | 28.4 | 28.0 |
| Worst-group accuracy % | 80.16 | 62.66 | 97.26 | 89.98 |
| Recurrences per eligible transition % | 1.98 | 0.60 | 1.12 | 0.09 |
| Updates to 80% mean shift | 72 | 108 | 24 | 24 |

Combined minus flat lost 7.81 points [−18.91, 3.28] and 2.46 [−8.09, 2.11]. It reduced recurrence by 22.6 [11.0, 31.6] and 12.6 [6.2, 19.2] events. Protection changes exposure to future relapse. Switch risk sets totalled 598.8 input-transitions under combined versus 1,320.8 under flat.

**Dependency audit.** A directed nuisance edge is sensitive if toggling its one nuisance bit changes the hard decision. At round ten, all 32 complete regions per flat parent had changed in membership or conclusion, yet 63.2 and 4.4 original sensitive edges remained on held-out cubes. Combined retained 181.6 and 21.6. Across rounds, returning edge events were 358.0 and 145.2 under flat versus 42.0 and 35.6 under combined. Retaining a dependency can itself reduce its opportunities to return.

**Plateau.** Only hard and budget met the registered three consecutive absolute mean changes under .25 points. These were stalled trajectories. Ten rounds do not establish asymptotic convergence. No best round was chosen.

## 6 · Which labels should we buy?

Each acquisition policy fixes a permutation prefix before receiving labels. All use the same anchors and parent domain evaluations. No shortcut mask or donor label transfer is provided to the ranker. Formal selection scores each candidate by summing 1/(1 + previous hits) across its incident terms, complete regions or exact minimal reversal witnesses. After exhaustion, use absolute-margin uncertainty. Diversity maximizes minimum Hamming distance on the eight non-tag bits. Each prefix retrains from the parent for 30 steps. No new label is inferred from a prediction.

| Switch, shift % | 5 | 10 | 25 | 50 | 100 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 61.05 | 62.03 | 64.77 | 66.88 | 69.14 | 64.77 |
| Margin | 61.76 | 64.73 | 65.31 | 65.78 | 67.77 | 65.07 |
| Diversity | 63.87 | 64.38 | 66.09 | 68.55 | 69.73 | 66.52 |
| Contrast | 62.38 | 63.98 | 67.42 | 69.18 | 70.94 | 66.78 |
| Complete | 61.05 | 63.12 | 63.09 | 64.18 | 65.39 | 63.37 |
| Sufficient | 59.92 | 61.05 | 61.88 | 63.91 | 64.65 | 62.28 |

| AND–OR, shift % | 5 | 10 | 25 | 50 | 100 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Uniform | 74.80 | 76.95 | 79.88 | 82.73 | 83.75 | 79.62 |
| Margin | 76.99 | 78.28 | 79.49 | 80.94 | 82.30 | 79.60 |
| Diversity | 76.21 | 80.70 | 81.48 | 83.01 | 84.57 | 81.20 |
| Contrast | 75.00 | 77.15 | 80.31 | 83.09 | 82.89 | 79.69 |
| Complete | 76.37 | 75.82 | 75.82 | 76.13 | 75.98 | 76.02 |
| Sufficient | 75.70 | 75.70 | 75.70 | 75.51 | 78.55 | 76.23 |

Contrast minus diversity averaged +0.26 [−1.96, 2.48] and −1.51 [−2.62, −0.52]. No formal method cleared +2 over each nonformal comparator on both tasks.

## 7 · What a purchased label revealed

At 100 additional labels, contrast found 62.2 and 46.8 errors. Diversity found 44.8 and 28.4. Complete coverage found 29.2 and 3.8. The method finding more failures did not consistently teach a more accurate function. Repetition of similar examples, coverage of different cores and optimization effects are possible explanations. These data do not separate them.

After 100 complete-guided queries, 56.3% and 54.6% of complete-region membership instances remained semantically unknown. Contrast left 81.4% and 81.1% unknown. These figures count overlaps. The census is computed before scoring the fitted model. Unknown endpoints never supply supervision. Sixty masked reruns, all budgets and policies on one seed per task, reproduced every loss and tensor after replacing inaccessible training labels with a different sentinel.

**Boundary under full semantic access.** For a fixed correct anchor a minimal reversal support B is a necessary clause in matching literals. Changing exactly B in the Boolean cube gives a verified reversal. Use the union of nuisance-only minimal witnesses whose predicted labels disagree with truth. These are unrestricted full-evidence diagnostics, separate from acquisition.

| 30 steps | Switch % | AND–OR % |
|---|---:|---:|
| 32 verified points | 68.01 | 82.85 |
| Boundary witnesses | 70.98 | 83.55 |
| Matched random errors* | 68.28 | 83.63 |
| Boundary + bad fragments + pure terms | 70.62 | 83.55 |
| Full-domain BCE correction | 71.41 | 84.96 |

Boundary sets averaged 62.4 and 39.6 points. Against count-matched errors*, the gain was +2.70 [1.80, 3.87] with all five Switch differences positive, then −0.08 [−1.37, 1.21] on AND–OR. Asterisk denotes post hoc comparison. The combined role arm adds 0.2 times average worst bad-fragment BCE and 0.2 times BCE on the union of fully legitimate sufficient terms when available.

These binary domains do not provide a distinct multivalued general-reason comparison.

## 8 · Teaching relations

Truth establishes constant labels across all 16 nuisance variants per anchor. Opposite pairs use the first independently labeled anchor of the other class. Each arm starts with the same 32-point correction batch and adds a single objective. The verifier enumerates hard predictions afterwards. Passing a relation does not imply either endpoint is correct.

| Auxiliary loss | Switch % | AND–OR % | Matching postcondition, mean count |
|---|---:|---:|---|
| Opposite signed margin | 67.97 | 82.85 | Unequal pairs 29.0 / 31.4 of 32 |
| Orbit variance | 67.97 | 82.85 | Constant orbits 4.8 / 15.6 of 32 |
| Conditional variance | 67.93 | 82.85 | Constant orbits 1.0 / 6.4 of 16 |
| Hidden contrast | 68.05 | 82.85 | Constant orbits 4.8 / 15.6 of 32 |
| Higher-order margin | 67.58 | 82.93 | Joint relation 1.4 of 16 / 5.6 of 14 |

The signed gap is (2y−1) times anchor logit minus opposite logit, with the difference inside the multiplication. Penalize positive shortfall from one at weight .2. Invariance penalizes within-orbit sigmoid variance at .2. Conditional restricts to core bit zero set to one. Contrast uses normalized hidden cosine similarity against the opposite anchor and a nuisance-bit-flipped positive, softplus of their gap divided by .2, weight .1. Higher-order penalizes the shortfall of the minimum logit over a positive orbit minus its opposing anchor from one, weight .2.

The joint check requires all orbit decisions to agree and differ from the opposing anchor. Even a logit gap of one permits two predictions on the same side of the zero threshold. None of the five treatments achieved universal orbit invariance on any parent. Hidden contrast is assessed behaviorally. A relation in input space does not establish a particular internal representation.

[All relation denominators and measurements](cells.csv)

## 9 · Probability and repair priority

For declared law P, risk is the mass of the intersection with error, including zero-mass regions. With partial labels, verified error mass is a lower bound and adding unknown mass gives an upper bound. This comparison uses full evidence. A PSDD is fitted separately to the 16 nuisance observations per train tag with one pseudocount per assignment. Arithmetic-circuit output is checked against (count + 1)/32. Combine with uniform tags and independent uniform cores. This misses dependence between core and nuisance.

Mean absolute region-risk errors versus clean, uniform and reversed laws were .0219, .0046, .0218 on Switch and .0109, .0036, .0071 on AND–OR. These are discrepancies on declared simulation laws. No future distribution is inferred.

Rank nonempty bad fragments of up to eight complete reasons and train on their deduplicated errors. Compare equal region caps and optimizer steps. Row count differs.

| Priority | Rows Switch / AND–OR | Shift % Switch / AND–OR |
|---|---:|---:|
| Logical region size | 145.4 / 89.2 | 69.65 / 81.68 |
| Uniform random region | 99.6 / 66.6 | 67.23 / 81.05 |
| Estimated region mass | 149.2 / 81.6 | 69.49 / 80.70 |
| Estimated error mass | 146.0 / 84.2 | 68.87 / 80.86 |
| Error fraction | 114.2 / 80.8 | 70.23 / 82.46 |
| Maximum true environment risk | 145.2 / 89.4 | 68.28 / 82.46 |
| Estimated removable BCE | 134.6 / 80.4 | 68.59 / 78.75 |

Worst environment uses privileged knowledge of all three laws, a simulation reference. Removable BCE sums estimated mass times initial BCE on errors. It is a proxy assuming those losses could disappear without spillover. Actual gain over parent per 30-step intervention was +7.93 and +3.13 points for this proxy, versus +9.57 and +6.84 for error fraction. No probabilistic priority showed a consistent advantage over logical size.

[Region risks](risk.csv) · [Calibration](calibration.csv)

## 10 · Decision and limitations

**Explainability.** Prime cubes, complete reasons and minimal contrasts describe the current finite classifier. Overlap and predicate choice matter. Every reported region is conditional on its tag and measured decision table.

**Diagnosis.** Independent labels partition every region. Membership alone is insufficient. Contrastive acquisition discovered more errors than complete coverage. It should not be used as a substitute for semantic verification.

**Learning.** Two useful comparisons survived scrutiny as limitations. First, covering many verified errors produced substantial gains, but the choice of the full bad union did not beat similarly large random error sets. Second, projection and replay reduced instability, while the combined approach retained more original sensitivities and corrected fewer errors. Hard preservation can be satisfied trivially by refusing to move.

**Verification.** Full endpoint checks can distinguish fixing initial errors from making all members correct, and protecting original decisions from maintaining optimization progress. They cannot establish behavior beyond the enumerated domain. Multiple tasks share construction assumptions, one architecture, and five seeds per task. The limited-label regime charges each query even though an oracle knowing the mask could propagate many labels for free. No cost advantage under a different semantic contract follows.

**Recommendation.** Keep logical regions as explicit, checkable repair specifications. Do not promote maximum-fragment loss or coverage-based querying as generally superior. The most informative exception was the Switch boundary result. It did not transfer. Neither progression test passed. No real-image transfer or further campaign was initiated.

A future decision would need to distinguish a gain in **stable corrected errors at a fixed regression budget** from one in unconstrained accuracy. The present 2% acceptance mechanism stalled on its own, while the combined proposals never activated the cap. These data cannot identify the optimal trade-off.

[Screen results](gates.csv) · [Executable tests](test_record.py) · [Artifact manifest](raw.sha256)
