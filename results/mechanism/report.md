# Where does the repair gain come from?

12 December 2026 · Follow-up within Z2–Z4 · [Protocol](../../docs/decisions/039-mechanism.md) · [Reproduce](../../docs/mechanism-reproduction.md) · [Paired tests](paired.csv) · [Earlier study](../depth/report.md)

**Minimality made discovery more efficient. Once valid examples were available, minimal examples had no consistent repair advantage.** On deeper networks, training on a pool of verified errors gained 7.65 percentage points of reversed accuracy over continuation. Preserving logits added 1.02 points on the same errors. The latter gain came from preventing regressions despite correcting fewer previously wrong decisions. On the original networks, preservation cost 0.61 points of reversed accuracy while improving uniform accuracy.

![Paired training runs with mean reversed accuracy](paired.png)

Each thin line joins the same seed under two interventions. Thick lines show means. Panel A uses a restricted set of sources that admit both types of valid edit. Panels B and C share the blind acquisition pool. Do not compare absolute results across A and B as a randomized treatment.

## Evidence units and historical reanalysis

The earlier 600 branches shared ten parents and five seed blocks. We paired by parent and seed. The historical 17 versus 5 discovery result had 12 anchors favoring minimality and zero favoring the matched control. With only five independent sign choices at the seed level, its two-sided sign-flip p was 0.0625. For the original 14 versus 9, discordances were 8 and 3, p = 0.4375. The historical deep preservation increment was **+0.44 points [−1.67, +2.65], p = 0.75**. Original preservation was +1.62 [0.05, 3.36], p = 0.25. The discrete test and small-sample percentile interval need not agree.

The new protocol fixed seeds 101–120 before collection. Each seed generated a new permutation, 4,096 training draws and paired original and deeper parents. Training used 300 updates. Both models shared the same 16 distinct repair sources with correct aligned predictions. The Boolean task and development split stayed fixed. There are 20 paired draws per architecture, never 40 independent tasks. The 360 main intervention branches and 634 post-inspection single-example branches are repeated measures.

Uncertainty uses 50,000 paired seed resamples for the fresh study and all 3,125 resamples for historical results. The tests enumerate all sign assignments to nonzero paired differences, conditional on exchangeability of signs under the null. Holm adjustment applies to the two prespecified deep contrasts only. These are model-based reference tests on a development task. They do not provide evidence of transfer to independent datasets. No sealed or official data was accessed.

## 1. Discovery with equal candidate budgets

Both policies examined the same 469 nonidentity edits within radius three and had one validation slot per anchor. The minimal policy samples uniformly among inclusion-minimal flipping masks. The control matches the exact sampled edit size, then samples uniformly among all flips at that size using a separate random stream. An empty family yields no hit. Independent validation checks quantized decision reversal and preservation of the original eight source bits. No semantic predicate enters ranking.

|Architecture|Realized hits per 320 slots, minimal / matched|Expected hits per 320, minimal / matched|Paired expected benefit per 16|
|---|---:|---:|---:|
|Original|68 / 23|63.38 / 25.78|+1.88 [1.60, 2.15]|
|Deeper|56 / 8|56.91 / 9.54|+2.37 [2.03, 2.72]|

Both policies have exactly the same distribution of sizes for a given anchor. The expected control success is the sum over lengths of the minimal policy's length probability times the valid fraction of flips at that length. The expected difference favored minimality on every seed for both architectures. Deep Holm-adjusted p = 0.00000381. This isolates a property of candidate selection beyond edit count on these parents. It does not separate a certificate from the edit distribution induced by its rule. [Paired anchors](anchors.csv)

## 2. Does a minimal counterexample train a better classifier?

The next comparison conditions on both policies already having a valid error. We searched all aligned common-correct repair anchors with equal candidate access. On average 119.5 of 799.95 original and 102.35 of 799.95 deep anchor rows admitted both a minimal and a nonminimal valid flip of the same size. These rows can share sources. We greedily chose up to eight distinct sources per seed. Each pair has the same source, true class, edit count and validation outcome. The two sets have distinct masks within each arm and identical pairwise Hamming distance matrices. The original models gave 160 pairs and the deeper ones 157, with seven instead of eight pairs on seeds 108, 110 and 117.

|Matched validation pool|Minimal|Nonminimal|Minimal minus nonminimal, points|
|---|---:|---:|---:|
|Original, mean loss|54.79%|54.96%|−0.17 [−1.21, 0.82]|
|Original, preservation|54.67%|54.85%|−0.18 [−1.21, 0.91]|
|Deeper, mean loss|74.58%|76.70%|−2.11 [−3.46, −0.80]|
|Deeper, preservation|75.29%|77.66%|−2.37 [−3.58, −1.16]|

Each branch started from the same parent with identical training minibatches, optimizer and 40 updates. Replaying the same minimal examples with a fresh list produced bit-identical parameters for every parent. This is an implementation and determinism check. The optimizer receives examples and labels, with no input for proof provenance. Holding examples, initial state, gradients and randomness fixed makes every successive optimizer state identical by induction. Any improvement here must pass through the chosen examples or the loss.

The matched design still changes actual coordinates and margins. It targets a restricted overlap population and uses extensive semantic validation. It cannot establish a universal causal effect of minimality for arbitrary inputs. [Branch-level outcomes](branches.csv)

### Follow-up on the harder nonminimal errors

After inspecting that contrast, we trained each of the 317 pairs in isolation, one 40-step branch per endpoint. All 634 fits corrected the supplied witness. The mean parent wrong-class logit advantage on deep networks was 1.74 for minimal and 3.04 for nonminimal examples. Nonminimal severity was higher in 133 of 157 pairs.

Averaging pairs within seed, the deep nonminimal advantage in isolation was just **+0.18 points [−0.07, 0.44]**. Among 104 pairs with equal numbers of reversed majority codes it was +0.14 [−0.13, 0.41]. The original single-example advantage was +0.42 [0.14, 0.69]. These observations motivate an interaction hypothesis. Training on a set also changes per-example weighting and optimization dynamics. The experiment does not identify a specific interaction or prove that severity mediates the effect. [Individual witnesses](severity.csv) · [Seed-level contrasts](isolated.csv)

## 3. Which part of the objective helps?

Return to the original blind search over 16 anchors. Enumerate up to four uniformly ordered minimal alternatives per anchor and retain independently verified same-source errors. The average pool held 13.45 original or 10.75 deep errors. The pool arms all consume identical examples within a parent. Training replay is 128 draws per step. The loss adds mean cross-entropy on the pool and, where indicated, 0.1 times the corresponding squared logit change on previously correct training draws.

|Objective|Original reversed|Deep reversed|Deep aligned|Deep uniform|
|---|---:|---:|---:|---:|
|Continuation|42.97%|63.80%|100%|88.90%|
|Verified pool|54.93%|71.45%|99.72%|89.33%|
|Pool + common logit offset|54.94%|71.45%|99.74%|89.43%|
|Pool + half-margin|54.34%|72.52%|99.95%|90.69%|
|Pool + full logit MSE|54.31%|72.47%|99.95%|90.67%|

The deep pool gained 7.65 points [4.71, 10.86] over continuation. This intervention adds validated error supervision and additional loss weight. It does not estimate the gain over all possible equal-sized replay policies. Full preservation gained **1.02 points [0.16, 2.02]**, positive on 14 of 20 seeds, Holm-adjusted p = 0.0410. The original counterpart was −0.61 [−1.19, −0.12]. It retained more aligned and uniform behavior while losing some shifted utility.

For two logits with changes a and b, the exact identity (a² + b²)/2 = ((a + b)/2)² + ((b − a)/2)² separates common displacement from decision-margin movement. The center-only penalty had a mean deep effect of 0.00 points [−0.10, 0.10]. The half-margin penalty gained 1.08 [0.21, 2.08]. This intervention identifies the margin term as the useful component here. Nonlinear training means the two separately fitted effects need not sum to the full effect.

### Exact accounting of the net gain

Relative to a common parent, a repair's change in accuracy is (new corrections − new regressions) divided by the number of rows. The deep reversed slice contained 816 assignments across 51 development sources, shared across seeds.

|Deep repair|Mean corrections|Mean regressions|Net correct rows gained|
|---|---:|---:|---:|
|Pool only|133.50|51.20|82.30|
|Pool plus full preservation|120.65|30.00|90.65|

Preservation prevented **21.20 regressions** while giving up **12.85 corrections** per seed, a net 8.35/816. Both approaches fixed all 215 deep pool examples. Across all development rows, the preserved model changed 75.8 fewer decisions and gained 1.34 points of uniform accuracy. Thus the extra benefit is compatible with a more conservative decision boundary, independent of any difference in supplied examples.

For each source let q be the fraction of its 64 nuisance completions assigned class one. Mean 2q(1−q), the exact disagreement probability of two independent uniform completions, fell from 13.93% to 13.43%. Yet the mean number of sources with any inconsistent prediction rose from 30.2 to 32.1 of 51. Partial sensitivity diminished on average without achieving broader exact invariance. This is a diagnostic, not a mediation proof.

## 4. Why 33 positive-support explanations failed

We rechecked all 160 prior anchors, enumerating every one of 16,384 conjunctions per anchor. A second implementation independently conditions or marginalizes each coordinate and matches every mass and success count. The 127 feasible and 33 infeasible cases reproduce. For each failure we tested all nonempty subsets of the Bayesian, uniform, upweighted reversal and strict reversal endpoints, with both conditional rates at least 95% and positive support at every included endpoint.

- **All 33 had the same unique minimal obstruction, strict reversal alone.** No conflict between individually feasible environments was needed.
- In 19 cases even classifier retention alone could not reach 95% with support. In 14 cases retention and truth were each feasible separately but incompatible on a single anchored conjunction. The semantic criterion alone was always feasible.
- The best attainable common threshold ranged from 23/48 to 15/16. The [exact records](obstructions.json) include optimizing masks, minimal endpoint subsets, counts and constructive witnesses.

Widening the vocabulary to a disjunction of two complete assignments resolved all 33. Keep the original correct anchor and a strict-reversal point with the same class where both classifier and truth agree. This gives both rates one and nonzero evidence in all four environments. The price is extremely narrow coverage, just 2/16,384 under uniform weighting.

Only three cases admitted the second point within the original source. In the other 30, no strict-reversal point on that source had the required prediction. Since truth is constant within source, **no positive-mass, same-source subset can satisfy the classifier requirement** there, even with arbitrary Boolean syntax. The original conjunction problem permits multiple sources. The same-source impossibility is a separate, stronger constraint. This distinction separates limited vocabulary from genuine source-specific impossibility.

## 5. Scope and integrity

No additional vision tuning or agent inference was performed. The negative [vision and agent findings](../depth/report.md) remain intact. The [offline feedback replay](feedback.csv) confirms that, after first-round success, the role-prompt policy achieved 0 versus 25 second-round hits from repeating its initial action. Memory achieved 18 versus 25. The generalist repeated its rule on its six successful episodes out of 40. The [future comparison criteria](../../docs/mechanism-reproduction.md) remain locked and unapproved.

Measured training run scopes were 12.66 s for the paired study and 34.32 s for singleton fits including prediction replays. Separate audits, analysis and serialization outside these timers are excluded. All results concern one fixed development task. No paid requests, credentials, cloud workloads or remote pushes were involved.

