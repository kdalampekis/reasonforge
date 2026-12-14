# What does a new explanation add after repair?

**ReasonForge · LR-03 · 13 December 2026**
Local empirical and mathematical report for discussion with Professor Adnan Darwiche

**Repetition helped. Fresh explanation ranking did not earn the credit.** On the original switch task, five rounds of verified error training raised shifted accuracy from 58.31% to 82.30%. Repeating the first batch reached 82.82%. Recomputing reasons and preferring errors with multiple minimal reversal routes reached 80.45%.

![Shift accuracy and recurrence](trajectory.png)

**The consequential control was optimizer state.** On the prespecified shortcut subset, one continuous fit on a fixed stream fell 5.67 percentage points behind the same data with four Adam resets. Relative to the reset control the apparent advantage of recomputing reasons disappeared. This comparison isolates the reset intervention on that stream.

**Logical structure can reach the gradient.** A group mean can collapse to fixed instance weights. The actual LR-02 preservation loss contains a maximum and resisted this reduction. In LR-03 the strongest new-panel gain from retaining a grouping was 0.305 points for worst-group mean optimization. No objective passed the registered two-point screen.

**A useful asymmetry.** A region validated everywhere against truth contains zero current teacher errors by construction. It can preserve correct behavior. A student relying on it can miss the very cases requiring correction. The contribution of this selection effect remains open.

[Five-cycle protocol](protocol.md) · [Expansion](extension.md) · [Reproduction](reproduction.md)

## 1 · Exactly where grouping disappears

Read [lossfn](../transfer/engine.py) together with [make](../transfer/signals.py). Write bᵢ = softplus((1−2yᵢ)zᵢ) and A = mean anchor BCE. Continued training uses A. Point and region training use J = (A + C)/2.

**Proposition.** For fixed group coefficients αⱼ and within-group weights πⱼᵢ independent of parameters, C = Σⱼ αⱼ Σᵢ πⱼᵢ bᵢ = Σᵢ wᵢ bᵢ where wᵢ = Σⱼ αⱼ πⱼᵢ. The proof exchanges two finite sums, counting repeated occurrences separately. Differentiate term by term for the same gradient wherever defined. The same selected subgradient convention is needed at kinks.

For point slots wᵢ is multiplicity divided by slot count. For uniform LR-02 regions each matching term of anchor a contributes 1/(64 × number of terms at a × term size) to each member. Probability variants normalize the empirical or smoothed masses within each term. One-draw variants reduce to weights **conditional on the sampled rows**. Sampling occurred before the 30 full-batch updates.

Identical initialization, optimizer state, minibatch weights and update rules then give identical trajectories by induction in exact arithmetic. Equal expected weights alone do not suffice under stochastic gradients or Adam. Floating reductions can differ. Regrouping preserves a mean only if it preserves effective weights. Equal raw multiplicity alone is insufficient across unequal group sizes.

**Independent implementation check.** Reconstructed group membership by XOR enumeration and nested means using softplus on all 48 original pilot parents. Compared actual BCE and differentiated differences over all parameters.

| Reduction | Maximum absolute loss gap | Maximum coordinate gradient gap |
|---|---:|---:|
| Interaction slots to counts | 6.79 × 10⁻¹² | 3.62 × 10⁻¹¹ |
| Region mixture to nested means | 8.65 × 10⁻¹³ | 4.66 × 10⁻¹² |

These are numerical checks of algebraic identities. [Per-parent audit](equivalence.csv)

## 2 · What survives the reduction

The LR-02 legitimate-region objective adds 0.2 times the average over validated groups of maxᵢ∈G [1−(2yᵢ−1)zᵢ]₊ to J. Defect uses the initially incorrect members of invalid regions. Joint adds both terms. Direct uses same-source orbits. Empty families contribute zero. A hinge penalty cannot certify the trained model.

**Counterexample.** Hold labels, multiplicity and group sizes fixed. Give four rows hinge values (4,3,2,1). Pairing (4,3) and (2,1) yields mean maximum 3. Pairing (4,1) and (3,2) yields 3.5. The active rows change. Even with a fixed partition, swapping the order of two hinge values inside a group changes its gradient support. No single constant vector of row weights represents this maximum for all logits.

An LR-02-style within-class reshuffle changed the initial loss and gradient in **48/48** pilot parents at tolerance 10⁻¹⁰. Maximum absolute discrepancies were 0.01447 and 0.05483 respectively. The earlier +0.010 point accuracy gap is compatible with different optimization trajectories. It does not demonstrate algebraic collapse.

Other LR-02 terms retaining relationships include 0.5 mean squared probability differences, 0.2 mean hinge on signed opposite-class logit gaps with target 1, 0.1 mean squared hidden differences, and 0.1 mean softplus of negative-minus-positive cosine divided by 0.2. Combo adds relation and legitimate hinge. Targeted freezes the output layer. Removing a term from the loss and restricting which parameters move are different interventions.

**Domain.** A tag fixes the source context. Four core and four nuisance bits vary freely. For an anchor, a sufficient mask fixes its matching literals. Enumerating all minimal such masks gives the complete reason as a disjunction. Minimal reversal masks give its dual clauses. Every subedit must preserve the decision for an edit to remain inside. Exiting only permits a reversal. Each training label comes from the independent task construction.

## 3 · Evidence boundaries and study order

**Initial development pilot.** Eight blocks 6117–6124 use disjoint previously unused tag blocks, four shortcut functions and two architectures per block. Target equals bit 1 XOR bit 3 when bit 0 is set and bit 2 otherwise. Train on four tags with one row per core per tag. Nuisance patterns align with truth at probability .94. Hold out four tags with 1,024 rows, two more unused. Uniform shift averages all rows. Clean reweights nuisance states to .94 alignment per source. Worst group minimizes accuracy by truth and shortcut output.

**Owner-directed extension.** After the failed pilot screen, the expanded request added controlled mechanisms. The development subset uses both architectures and the fourth shortcut of the same eight blocks. This reuse is exploratory. The fixed single-round comparisons were replicated on eight new blocks with 17-bit inputs, disjoint tags and no shared weights. Four blocks use majority of bits 0–2 and four use parity of bits 1–3. Results estimate that particular mixture. Core patterns recur. Nothing here demonstrates performance on natural data.

**Estimation.** Average within each seed before computing contrasts. Resample eight whole blocks 20,000 times. Intervals are marginal 95% percentiles. Multiple exploratory contrasts and only four blocks per new task preclude strong significance claims. No selection of a favorable checkpoint. The five-cycle primary statistic averages rounds 1–5. Its screen required ≥2 points over both verified and shuffled policies, positive lower bounds and final gains, and clean loss ≤2. The separate grouping screen requires ≥2 over both regrouping and verified on each panel, clean tolerance and positive new-panel lower bounds. Both failed.

**Computation.** Float64 CPU ReLU 32/16 or tanh 24. Parent Adam 120 steps at .01. Repair 30 steps per round at .003. Each repair starts from the preceding weights with Adam reset unless explicitly continuous. Predictions use strictly positive logits. Torch and NumPy decisions agree on replay. Prime families are checked against independent enumeration of feasible masks. These claims cover evaluated finite tables. No claims of real-arithmetic network verification or semantic inference from logits.

## 4 · Repeated learning

One slot per source among 15 nonidentity nuisance variants. Fresh chooses a random verified error when available. Otherwise use a valid filler. Static repeats its first batch. Reason ranks actual errors by violated prime clauses at correct anchors or satisfied sufficient terms at incorrect anchors. Shuffle permutes those scores within eligible errors. Random draws uniformly regardless of correctness. Continue uses anchors only. Scratch follows fresh's selected data from the untrained initialization and omits pretraining.

| Shift % | 0 | 1 | 2 | 3 | 4 | 5 | Mean 1–5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh | 58.31 | 64.39 | 70.54 | 75.66 | 79.55 | 82.30 | 74.49 |
| Static | 58.31 | 64.39 | 70.92 | 76.50 | 80.19 | 82.82 | 74.96 |
| Reason | 58.31 | 64.06 | 69.74 | 74.35 | 78.17 | 80.45 | 73.36 |
| Shuffle | 58.31 | 64.35 | 70.80 | 75.52 | 79.90 | 82.89 | 74.69 |
| Random | 58.31 | 63.64 | 68.33 | 72.49 | 77.07 | 80.49 | 72.40 |
| Continue | 58.31 | 58.59 | 58.74 | 58.90 | 59.04 | 59.23 | 58.90 |
| Scratch | 49.99 | 68.20 | 72.71 | 75.39 | 79.46 | 82.38 | 75.63 |

Reason lost 1.131 points [−1.460, −0.833] to fresh and 1.336 [−1.726, −0.949] to shuffle on the trajectory. Both losses occurred in every block. Final reason minus fresh was −1.849 [−2.811, −1.051], with −3.198 on ReLU and −0.500 on tanh. Fresh beat random by 2.082 [1.731, 2.455] on trajectory. Fresh minus static ended at −0.522 [−1.271, 0.224]. Scratch receives a stream acquired by another model. It is not a stand-alone discovery method.

**Stopping.** Fresh mean gains by round were 6.08, 6.15, 5.12, 3.89 and 2.75 points. Improvement slowed but persisted. In the last step 10/64 reason models and 5/64 fresh models declined. No optimal stop follows.

[Full cells](cells.csv) · [Seed blocks](blocks.csv) · [Paired intervals](paired.csv)

## 5 · More corrections, more forgetting

For each held-out assignment, a correction is wrong → right. A regression is right → wrong. Split regressions into first observed failures and recurrences after at least one earlier error. Repeated transitions count separately. The following totals average over parents across five rounds per 1,024 assignments.

| Policy | Corrected | First failures | Recurrences | Final clean % | Worst % |
|---|---:|---:|---:|---:|---:|
| Static | 363.28 | 89.77 | 22.56 | 86.49 | 71.65 |
| Fresh | 405.41 | 87.84 | 71.95 | 88.47 | 66.53 |
| Reason | 438.98 | 103.64 | 108.67 | 87.32 | 63.26 |
| Shuffle | 413.50 | 87.02 | 74.80 | 88.91 | 67.95 |
| Random | 348.50 | 67.36 | 53.97 | 89.57 | 60.67 |

Reason caused 36.72 more recurring events than fresh [25.39, 50.25], including 63.06 on ReLU and 10.38 on tanh. The difference in corrections alone gives the wrong ranking. Recurrence counts also depend on how many opportunities to regress arose.

**Exposure.** Fresh used 265.81 distinct additional rows and 214.08 current-error slots out of 320. Reason used 247.16 and 220.36. Static used 64 distinct rows. By the fifth acquisition, only 7.72 static rows still failed on average. After five rounds fresh retained 18.12 sources with an available error, down from 62.89. Each policy was monitored on the same 1,024-row training domain.

**Efficiency.** Fresh gained about 0.090 points per distinct added row, reason 0.090 and static 0.383. With five 1,024-row pre-update scans, gains per 1,000 monitored classifier rows were 4.69, 4.32 and 4.79. The 1,024 semantic rows are cached once from 64 source labels. Later rounds acquire zero new independent labels. A ratio per additional new label is undefined. Monitoring charges even static for unused diagnostics. These are accounting ratios, not marginal returns.

[Round costs](costs.csv) · [All outcome means](means.csv)

## 6 · Is it the explanation or the optimizer?

Use the same 16 development parents throughout this page. Every five-round arm uses 320 slots and 150 updates. Frozen ranks currently verified errors using original reasons. Adaptive uses fresh reason ranking until a training recurrence triggers preference for historically wrong points with a minimal reversal bonus. The continuous control chooses five batches solely from the parent and runs a single optimizer. Reset uses the same stream but clears optimizer state between blocks. Training weights persist throughout.

| Shift % | 1 | 2 | 3 | 4 | 5 | Clean at 5 |
|---|---:|---:|---:|---:|---:|---:|
| Continuous | 69.73 | 72.38 | 75.04 | 77.19 | 79.12 | 84.75 |
| Reset | 69.73 | 73.54 | 78.44 | 81.90 | 84.79 | 88.02 |
| Frozen reasons | 69.73 | 74.08 | 78.91 | 81.68 | 85.03 | 90.61 |
| Fresh reasons | 69.73 | 73.78 | 77.91 | 80.78 | 84.18 | 90.51 |
| Adaptive | 69.73 | 73.78 | 78.27 | 82.16 | 85.73 | 91.68 |
| Random | 68.80 | 72.85 | 77.12 | 81.13 | 84.83 | 91.41 |
| Verified | 69.91 | 74.96 | 79.38 | 83.35 | 86.16 | 91.82 |
| Static | 69.91 | 75.68 | 80.41 | 83.47 | 86.48 | 90.45 |

Continuous minus reset was −5.670 points [−6.036, −5.249]. Relative to reset, frozen was +0.238 [−0.543, 1.001], fresh reasons −0.610 [−1.746, 0.385], adaptive +0.940 [−0.024, 1.959]. A comparison only with continuous training would have credited a difference in optimizer state to mathematical diagnosis.

Fresh reasons broke 31.38 originally correct audit decisions at round five versus 59.00 for reset, while correcting 247 versus 280.88 original mistakes. Verified training broke 21.31 and corrected 257.19. These counts compare endpoints to the parent. They differ from cumulative transitions.

[Development outcomes](dev_means.csv) · [Paired differences](dev_pairs.csv)

## 7 · What the decision function retained

On training tags, count sufficient terms S, necessary clauses N and average complete-reason volume V out of 256 assignments per anchor. Count directed nuisance edges whose prediction sensitivity appeared (+) or disappeared (−) relative to the parent. A switch means the same input gained sensitivity to one bit and lost it to another. Counts describe mathematical behavior. They cannot establish a causal internal shortcut.

| Fresh reason cycle | S | N | V | + | − | Switch | Kept |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 243 | 374 | 51.1 | 0 | 0 | 0 | 69.6 |
| 1 | 258 | 342 | 60.9 | 258 | 693 | 98.8 | 62.9 |
| 2 | 270 | 336 | 60.5 | 274 | 832 | 98.4 | 60.9 |
| 3 | 230 | 298 | 64.3 | 222 | 932 | 76.5 | 60.8 |
| 4 | 215 | 294 | 63.1 | 181 | 957 | 62.4 | 63.8 |
| 5 | 176 | 261 | 60.1 | 138 | 981 | 44.5 | 67.3 |

Kept counts original legitimate term instances whose **every** member still predicts correctly. At round five 168.63 sufficient and 189.25 necessary instances were new relative to the parent, counting changed conclusions as new. Normalized hidden variance across nuisance variants fell from .470 to .195, versus .170 for verified training. The ratio measures within-source variance divided by total hidden variance. Reduced variation alone says nothing about correctness.

**Bias and robustness.** Across 1,024 anchors per panel, 965 development and 605 new decisions admitted a nuisance-only reversal. Of 5,983 and 4,114 minimal reversal masks, 3,168 and 1,818 preserved class, including 1,749 and 1,130 nuisance-only masks. A changed core need not preserve source identity. Only nuisance interventions enter acquisition. The mean shortest unrestricted reversal distance fell from 1.269 to 1.067 in the table. It includes legitimate truth changes.

Under uniform completions, anchor-average correctness within the complete reason was 70.62% and 75.77%. Reliability is conditional on this law. Binary general and ordinary abstractions agreed on the checked first-anchor fixtures. No multivalued claim.

[Anchor checks](reliability.csv) · [All properties](dev_cells.csv)

## 8 · Soft preferences and hard evidence

On each nuisance menu, retain errors first if available. Strict filtering requires a one-bit minimal reversal and replaces missing slots with the anchor. Fallback prefers that reversal and otherwise uses verified errors, then a valid filler. Soft adds 0.5 to a uniform tie score. Mixed applies the preference on alternate anchor indices. Probability uses a weighted exponential race, doubling the smoothed nuisance count for preferred rows. Curriculum favors minimal reversals and shifts from shorter to longer edits halfway through. Necessary prefers the shortest minimal reversal.

| One round | Development % | New % |
|---|---:|---:|
| Parent | 63.12 | 69.78 |
| Random valid | 68.80 | 70.70 |
| Verified / two / complete | 69.91 | 70.86 |
| Strict | 68.30 | 71.01 |
| Fallback | 69.98 | 71.12 |
| Soft | 70.20 | 70.99 |
| Probability | 69.97 | 71.12 |
| Mixed | 69.59 | 70.86 |
| Necessary | 69.73 | 71.07 |
| Curriculum | 69.61 | 71.05 |
| Direct orbit hinge | 70.32 | 70.90 |
| Orbit maximum BCE | 70.14 | 70.86 |

Strict filtering dropped 21.38 of 60.31 available error slots and 11.75 of 37.81 respectively. Versus verified, it lost 1.605 points [−2.209, −0.958] in development and gained 0.153 [−0.244, 0.513] on new tasks. Fallback gained 0.262 [0.073, 0.500] on new tasks. This menu probes the LR-02 rejection issue under a new rule. It does not estimate recovery of the historical 867.

**An exact redundancy.** All anchors in these panels were correct. Any verified same-label error reverses the anchor decision, so it must break every matching sufficient term. Once errors are prioritized, an exit bonus cannot distinguish them. All three policies produced identical batches on all 32 parents, including fillers. This does not apply to the number of violated clauses.

## 9 · Retaining group information

Each group consists of all members of a sufficient term validated against the anchor label. Shuffle only within class **and size**, preserving multiplicity and effective mean weights. Let μ be group mean BCE, b individual BCE, p predicted probability. Add 0.2 times the stated reduction to verified J. Average over groups unless indicated. Empty families add zero, occurring in one new parent.

| Reduction | Dev gain | New gain | New 95% interval |
|---|---:|---:|---:|
| Mean μ | 0 | 0 | [0, 0] |
| Within-group max b | −0.055 | −0.079 | [−0.281, 0.153] |
| ½ log mean exp(2b) | −0.043 | +0.031 | [−0.006, 0.085] |
| Variance across μ | +0.018 | +0.043 | [0.006, 0.092] |
| Largest μ | +0.122 | +0.305 | [0.079, 0.568] |
| Mean top ceil(G/4) μ | +0.012 | +0.128 | [0, 0.269] |
| Within-group variance of p | 0 | −0.006 | [−0.018, 0] |
| Mean μ² | −0.006 | +0.006 | [−0.018, 0.037] |
| Largest hinge within group | +0.092 | +0.092 | [−0.012, 0.208] |

Gains compare original grouping to reshuffling, in points. The tail statistic is empirical CVaR at the rounded tail fraction. Probability variance equals half the average squared pair gap. Squared means include products across examples. They equal variance plus the squared grand mean, so their initial shuffle contrast matches variance even though later trajectories can differ.

**Signal check.** On new tasks the largest-μ arm changed initial loss by 0.00451 on average, gradient L2 by 0.283, update L2 by 0.213 and 0.854% of decisions. Mean pooling produced zero initial gradient gap and zero decision differences. Largest μ beat verified by 0.208 [−0.031, 0.427]. Orbit maxima apply worst-witness training across all 16 nuisance variants of each source. Neither this surrogate nor an optimized hinge is a universal proof.

[Gradient and update measurements](new_geometry.csv) · [New contrasts](new_pairs.csv)

## 10 · Gradients and representations

Cross each operator with two selection policies. The formal arm prefers shortest minimal nuisance reversals with verified fallback. The control selects ordinary verified errors. The anchor gradient is the same type of preservation reference in both. This isolates a change in correction data rather than a formal gradient formula.

| Operator | Dev gain | New gain | New 95% interval |
|---|---:|---:|---:|
| Conflict projection | +0.391 | +0.122 | [−0.146, 0.439] |
| Tangent subspace | +0.391 | +0.153 | [−0.098, 0.452] |
| Rank two | −0.751 | +0.098 | [−0.098, 0.397] |
| Head only | +0.024 | −0.012 | [−0.061, 0.037] |
| Hidden consistency | −0.360 | +0.128 | [−0.159, 0.397] |
| Contrastive | −0.238 | +0.232 | [0.049, 0.427] |

For Adam proposal d and anchor BCE gradient g, subtract g times max(0,d·g)/max(10⁻¹⁸,g·g). The tangent variant removes both signs. Adam moments are retained. Projection activated on 30/30 formal development steps and 17.875/30 new steps on average. This establishes modification of updates, without guaranteeing finite-step preservation. Rank two truncates each cumulative weight change by SVD and restores biases. Head only discards non-head gradients.

Hidden consistency adds 0.1 mean squared hidden difference between each chosen variant and its anchor. Contrastive adds 0.1 mean softplus of the cosine gap (opposite anchor minus variant, relative to the source) divided by 0.2. The first available opposite anchor is fixed. Both relations use constructed labels.

The formal hidden arm reached 71.30% versus 71.17% for ordinary selection and 70.86% for verified alone on new tasks. Its development gain over ordinary selection had the opposite sign. The contrastive advantage averaged zero on majority and +0.464 on parity. These are small exploratory effects across many comparisons.

[Operators](extension.py) · [Development geometry](dev_geometry.csv) · [Full new table](new_means.csv)

## 11 · Teaching a new network

Start all students at identical untrained weights within parent. Use 120 Adam updates at .01 on anchor BCE. Property adds 0.2 mean maximum hinge over validated groups. Masked KD adds 0.2 soft-target BCE from teacher probabilities only on their unique union. Hybrid includes both. Every teacher hard prediction transferred there is true. Its confidence need not be calibrated or invariant. Soft targets are an experimental control.

| Student | Development % | New % |
|---|---:|---:|
| Labels | 63.12 | 69.78 |
| Masked KD | 63.07 | 69.72 |
| Property | 68.17 | 70.15 |
| Hybrid | 67.52 | 69.70 |
| Regrouped property* | 68.13 | 70.29 |
| Regrouped hybrid* | 67.02 | 69.85 |
| Equal-group BCE mixture* | 65.22 | 70.60 |
| Unique support BCE* | 66.00 | 70.62 |
| Equal-count uniform BCE* | 85.92 | 75.51 |
| Full cube BCE* | 86.51 | 82.08 |

Starred controls were added **post hoc** after seeing development results. Property versus labels fell from +5.048 [3.760, 6.519] to +0.372 [−0.751, 1.532]. Regrouping reduced the development gain attributable to the partition to +0.043 [−0.671, 0.690]. On new tasks the corresponding contrast was −0.140 [−0.555, 0.269].

**Equal-count comparison.** With identical BCE, changing only the support sampling rule gained 19.922 points in development and 4.895 [1.208, 8.856] on new tasks. New majority contributed +0.012, parity +9.778. The uniform sets contained 124.69 and 28.75 teacher errors on average, versus exactly zero under validated support. They also covered 63.75 versus 38.75 sources and 50.81 versus 39.56. Equal count does not equalize class mix, coverage, repeated anchors or difficulty. No single causal mechanism is identified.

[Supplement](student.md) · [Support census](support.csv) · [Paired comparisons](student_pairs.csv)

## 12 · Scientific disposition

**Established on these finite tasks**

- Sum and mean supervision can discard partitions algebraically. Maximum-based preservation generally retains them. We measured changes in actual gradients, parameter updates and decisions.
- Repeated exposure improved shifted accuracy well beyond continued anchor training. Fresh reason ranking underperformed both fresh verified examples and shuffled ranking on the five-round primary comparison.
- On a development subset, resetting Adam on a fixed stream accounted for a much larger change than refreshing the explanations. Increased corrections coexisted with increased recurrence.
- The union of fully legitimate regions excludes teacher errors by construction. On these tasks, restricting a student to this support can substantially reduce its access to alternative sources.

**Unresolved**

What fraction of the student gap comes from failure exposure versus source coverage, class balance or the distribution of edits? Can one combine preservation and correction without increasing recurrence? Does the optimizer reset result hold with another loss, architecture or data regime? The present comparisons do not answer those questions.

**Decision.** Neither progression criterion passed. No claim of a novel algorithm or general advantage of complete reasons is justified. A bounded negative finding about information loss and confounded iterative comparisons is defensible. Real-world validation is premature. A future benchmark would need an independent label-preserving transformation, source-disjoint holdout, matched optimizer resets, a strong static replay arm and a current-error control. No such campaign was opened.

The original five-cycle pilot and expanded development share data. The new panel evaluates the one-round mechanisms and students. It does not independently confirm the iterative trajectories. No official, sealed or external test sets were accessed. No agent expansion or paid inference.

[Reproduction record](reproduction.md) · [Five-cycle hashes](raw.sha256) · [Extension hashes](extension.sha256) · [Discussion slides](discussion.pdf)
