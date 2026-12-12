# Discovery before failure and the limits of repair

12 December 2026 · [Per-seed measurements](runs.csv) · [Paired intervals](summary.csv) · [Detailed tool evidence](evidence.json) · [Reproduction](../../docs/discovery-reproduction.md) · [Probability architecture](../../docs/probability.md)

**The largest observed discovery gain came from knowing which edits preserve meaning.** Given the same feasibility filter, several methods found exactly the same number of failures and produced different repairs. Estimated probabilistic risk improved on a simple logical coverage ranking in a second experiment. Ordinary uncertainty sampling was competitive or better.

The strongest mathematical result concerns the representation. Within a fixed library of two features, we can now certify the minimum number needed to restore feasibility for all five previously impossible affine-head problems.

## Evidence boundaries

Five model seeds (11, 23, 37, 53, 71) share development splits. Intervals are paired percentile intervals over all 3,125 ordered bootstrap resamples of those seeds. Their scope excludes split uncertainty and multiple-comparison correction. Follow-ups after inspection are identified below. No evaluation on a sealed or official test set. No new live model or cloud campaign. Synthetic full-domain censuses describe functions. Only training and repair labels were used for fitting. An arbitrary synthetic input may also be queried as an unlabeled function probe.

## X1 — Can we find failures without starting with failures?

A 14→32→16→2 ReLU MLP saw eight source bits and two three-bit redundant codes behind a different column permutation per seed. The independent label comes from the source formula. Each code's majority aligned with that label with probability 0.97 in the sampling model. The aligned and double-reversed development conditions are deliberately extreme. Parent mean accuracy was **100% aligned and 40.96% reversed**.

Each policy started from the same 24 correctly predicted aligned repair sources. It received only logits and edit masks for the 470 possible inputs in each radius-three Hamming ball. That is 11,280 model rows per parent, including centers, shared by all policies. Every policy got the same query cap. One proposal per source, at most 16, with a four-query prefix. The verifier compared independently reconstructed source and truth. Invalid proposals consumed attempts. Only validated errors supplied replacement labels for 40 AdamW updates. Zero errors leads to continuation. The evaluation condition, source bits, shortcut coordinates and hidden edit validity were excluded from blind ranking. The oracle got validity.

Formal selection computes inclusion-minimal contrastive supports and a dual inclusion-minimal sufficient reason over each ball. It prioritizes short contrastive edits. Hybrid breaks ties using single-bit margin effects. Failure means the strongest opposing margin, with no observed failures at initialization. Adaptive reuses previous successful edit patterns. Random flip samples from model-changing proposals. It was added during the follow-up. All methods pay the common exhaustive evidence cost, including baselines that could run more cheaply in isolation.

|Policy|Blind hits / 80|Blind shift accuracy|Filtered hits / 80|Filtered shift accuracy|
|---|---:|---:|---:|---:|
|Random|1|43.21%|10|48.16%|
|Uncertainty|3|42.21%|20|45.64%|
|Occlusion|0|42.72%|52|55.42%|
|Opposing margin|0|42.72%|55|56.35%|
|Adaptive|0|42.72%|55|55.76%|
|Formal|5|44.19%|55|51.37%|
|Hybrid|6|46.86%|55|53.63%|
|Random flip|5|46.67%|55|54.49%|

Blind formal selection found a failure for three of five parents, retained 35/38 legitimate local reasons and gained 0.98 percentage points over random [−2.99, +5.74]. Only five of its 80 attempts were semantically admissible. The blind opposing-margin strategy never proposed an admissible edit. The validity oracle found 55 failures.

**Post-inspection feasibility filter.** Each ranking was passed through the same free admissibility predicate. This gives extra information about the domain. It is a separate regime. Formal and opposing-margin selection both found 15 failures over the five four-query budgets and 55 at the larger budget. At 16, formal averaged 9.6 distinct successful edit supports versus 8.4 for opposing margin. It preserved 33/38 versus 31/38 legitimate local rules and corrupted 474 versus 665 previously correct development decisions across all variants. Its reversed accuracy was 4.98 points lower [−6.79, −3.16]. Discovery count, diversity, preservation and predictive utility disagree.

The parity-code variant reached 100% mean reversed accuracy before repair. Only one filtered oracle-style failure was available among the queried centers. This failed to produce the intended strong interaction stress test. The legitimate marker control had no validated failure. A marker edit that changes the true label cannot count as a defect.

## X2 — What limited the previous CNN results?

|Hypothesis|Direct observation|Interpretation|
|---|---|---|
|Information redundancy|Parent gradient cosine for verified mean versus failure was 0.99956 on MNIST and 0.99898 on Fashion. Full oracle code averaging gave 0.99814 and 0.99165.|The initial directions nearly coincide. Distinct regional evidence can give nearly redundant updates.|
|Optimization|Relative gradient differences in norm were 14.0% and 21.9% for verified mean. Earlier whole-region accuracy remained nearly unchanged.|Scale and direction differ. The initial derivative cannot establish the whole trajectory or rule out a better optimizer.|
|Representation|The separate Boolean layer tests below prove a genuine loss of affine feasibility.|A mechanism exists on D0. Its contribution to the CNN outcome remains unproven.|
|Benchmark simplicity|Multiple filtered methods found the same 55 failures. The parity stressor saturated.|When opposing predictions and feasible edits are already available, many acquisition policies can tie.|
|Incorrect objective|All five earlier masked/refit models eliminated the old target. Seed 11 lost 18.25 points of independent accuracy.|Refutation alone fails as a utility criterion.|
|Limited coverage|The selected regions cover only 24.49% and 19.65% of all wrong code assignments on the 128 screened repair images. Within selected sources coverage is 65.99% and 62.82%.|Full coverage inside selected regions leaves many errors outside them.|

The gradient probe uses the same source labels, CE weight 1/4 and unit aligned consistency at the frozen parent. It excludes the common ordinary training term. FP32 reductions initially gave a few self-cosines slightly above one. We retained those diagnostics, recomputed reductions in double precision, and used the second results in the tables. The earlier [matched study](../regions/report.md) remains unchanged.

## X3 — Which representation is sufficient?

The original balanced requirement preserves eight training anchors per class, corrects one error, and enforces one decision across all 16 nuisance variants of each source. Requiring the correct labels on the 17 specified fibers is necessary for global feasibility. The two queries have different answers.

* All five input and first-hidden representations admit strict affine separators on the required fibers. The second hidden layer admits one only at seed 37. That separator varies across 102 sources. The [previous global impossibility proof](../regions/hull.json) still applies.
* **Seed 53 has an exact collision at input rows 303 and 1525.** They need opposite labels and have identical final quantized hidden vectors. No deterministic function of those vectors alone can implement both labels. Three other failing final layers have opposite-class hull intersections without detected cross-label equality. The remaining seed is globally obstructed by additional invariance.
* A linear probe for nuisance bit 8 separates four first-hidden representations and none at the last layer on these fibers. This does not establish independence or nonlinear information loss.
* With activations in their real scale and an L1 bound of one including intercept, all five first-hidden feature sets admit margin 0.01 and exclude 0.1. Ten initial Z3 calls returned UNKNOWN at 1.5 seconds. Separate integer separators and upper bounds from convex combinations of signed rows resolved those queries. For nonnegative weights summing to one, the infinity norm of the weighted signed row bounds any achievable minimum margin by duality. [Certificates and propagation traces](expansion.json) retain both cases. The timeout records are in [evidence](evidence.json).

### Exact minimum within the two-feature library

Append A = x0 AND x1 or B = x2 AND x3 to the frozen final vectors. The 0-feature impossibility was replayed. Test both singleton expansions and the pair. The two-feature combination supplies a known exact model through the positive sum of the gates.

|Seed|A alone|B alone|Minimum additions for global feasibility|
|---|---|---|---:|
|11|Impossible|Feasible|1|
|23|Impossible|Impossible|2|
|37|Impossible|Impossible|2|
|53|Impossible|Impossible|2|
|71|Impossible|Impossible|2|

In nine singleton cases exact opposite-class hull contradictions exclude all real affine heads. For seed 11 with B, the first pass forced 237 additional labels and returned UNKNOWN. Only sources 3 and 12 remained free. [The four branches](branches.json) contain three refutations and a strict integer separator for labels (1,1). Its decisions agree with the independent Boolean formula on all 4,096 inputs. This is a privileged feature library and an unbounded affine readout. No claim about minimum neural weight distance, arbitrary new features, or deployability of the coefficient sizes follows.

### Optimization against the same specified fibers

|Trainable scope, 120 updates|Mean required-row errors|Mean inconsistent sources / 256|Development accuracy|
|---|---:|---:|---:|
|Head|30.8|154.6|83.43%|
|Last two layers|10.0|78.4|87.82%|
|All layers|0|33.0|89.75%|
|Staged|0|38.6|89.88%|
|All plus representation penalty|0|28.2|89.39%|

Seed 37's trained head missed 11 required rows even though a separator exists for that finite requirement. This is direct evidence of optimization failure under this schedule. None of the reported trained candidates achieved global invariance.

## X4 — Joint interventions

For the first four gates of each hidden layer, evaluated all 256 removal subsets per parent. Independently replayed all 1,280 functions by zeroing activations instead of outgoing columns. [Evidence](evidence.json) contains mixed finite differences and context-averaged pair Shapley interactions, float CE gradients and Hessians, and same-source donor activation patch outcomes. The seven coordinates are improvements, corruptions, non-invariant source count, old rule removed, retained contextual rules, selected corrections and lost anchors. Across the five restricted games 93/140 pairs and 145/280 triples had a nonzero interaction on at least one coordinate. Conditional attributions are descriptive. They cannot establish separate causal circuits.

The best ablation pair by selected repairs minus anchor losses, with a rule-preservation tie break, supplied the sparse trainable columns. Under 60 matched updates the selected columns improved 47 full-domain decisions and corrupted 24 across seeds. Random pairs improved 52 and corrupted 41. All-parameter training improved 562 and corrupted 72. Neither sparse strategy corrected any targeted pool rows through gradient training. Ablation effects transferred poorly to the choice of trainable weights. The previous rank-constrained comparisons remain in the [earlier study](../regions/report.md).

## X5 — Native images and transfer

Using the opposite dataset's previously trained independent-code CNN as initialization, replace the final layer and train on 2,400 unmarked training examples for two epochs. Compare against identical scratch initialization and a shallow convolutional architecture. The independent source development set has 500 images per dataset.

|Method|MNIST|Fashion|
|---|---:|---:|
|Scratch|66.32%|66.48%|
|Pretrained head only|10.00%|8.72%|
|Fine-tune pretrained CNN|60.24%|50.72%|
|Shallow CNN|75.96%|72.04%|

Fine-tuning minus scratch was −6.08 points [−10.88, −0.84] and −15.76 [−18.68, −13.00]. This is short-budget cross-task transfer using local weights. The pretrained head-only baseline performed poorly.

For each model, selected the first eight correctly classified FP32 repair images, evaluated all 25 integer translations up to two pixels per axis, and replayed the dyadic decisions with independent padding. Of 8,000 translated predictions, 117 differed between arithmetic conventions, including three center predictions. A joint-only change occurs when both single-axis translations preserve the center but their combination does not. On scratch CNNs at least one such change occurred on 21/40 MNIST and 15/40 Fashion source-model pairs. The domain preserves every original pixel, but semantic invariance lacks independent adjudication. These are sensitivity findings, not verified natural shortcuts.

No real RGB data or relevant pretrained RGB weights were found locally. The [offline importer and exact requirements](../../docs/discovery-reproduction.md) cover Oxford pets, CIFAR-10 and Waterbirds. Their baseline runs remain blocked on data. No official test file was used.

## X6 — Bounded scientific decisions

The [configuration](../../configs/scientist.json) and [results](scientist.json) freeze three diagnostic decisions, three sequential training choices and the development acceptance gate. Fixed and heuristic runs each produced an accepted candidate for 5/5 seeds. Seeded random selection succeeded on 2/5. Diagnostics scored 3/15, 15/15 and 4/15 respectively for fixed, heuristic and random. The heuristic encodes the rubric and can use previous results. Fixed and heuristic shared strong interventions. These measurements test execution, access and scoring. They do not evaluate real agents.

The bridge supports a single provider, role-specific providers and a memory condition with bounded earlier summaries. All three live arms are disabled. Six requests per campaign at 4,096 input and 256 output tokens allow at most 90 requests, 368,640 input and 23,040 output tokens across 15 live campaigns. At hypothetical ceiling rates of $10 and $40 per million respectively the estimate is $4.608 before any overhead. These are scenario rates, not a quote or authorization. Actual approved and incurred spend is **$0**. No retries or remote endpoint are enabled. A deployment must enforce its provider's full billing and tokenizer rules.

## PR1–PR12 — Probabilistic reasoning

[Architecture and guarantees](../../docs/probability.md) define the probability tools. The input priors here are explicit scenarios, not estimates of natural frequency. Uniform weights every D0 row equally. Aligned and reversed weight the preferred three-bit code 21 times each other code conditional on the independently known class. Every input retains positive mass. These analyses are retrospective, separate from X1.

|Prior|Mean logical greedy length|Minimum 95% length|Mean conditional gap|Mean target risk|Paired flip probability|
|---|---:|---:|---:|---:|---:|
|Aligned|5.0|2.0|2.53%|0.27%|49.46%|
|Uniform|5.0|3.0|30.00%|0.94%|28.78%|
|Reversed|5.0|2.8|88.40%|4.96%|49.46%|

For each parent the same original target guarantees its class under every prior. The gap is the guaranteed model probability minus independent probability of that label given the reason. Risk additionally accounts for reason frequency. Each 95% reason was found by cardinality search. The logical reference is an inclusion-minimal greedy reason. Length differences can reflect the search objective as well as relaxation. Boolean SAT over the compiled decisions, integer SMT over the network and exact SDD counting agree on all five guarantees. Positive-support weighted inference agrees. Across eight candidate reasons per parent, the top risk slot changed under the reversed prior only for seed 71. Regions overlap and their risks cannot be summed.

**Witnesses and interventions.** For each prior and seed, a most probable violating assignment, an SMT-selected eligible row and a random row all tied in mass on the restricted repair pool. Every witness was independently validated. Minimum weighted decision change subject to making each repair fiber constant reduced reversed-prior drift from 7.79% to 2.66% compared with unweighted majority, but increased whole-domain error from 38.26% to 47.32%. Under alignment, drift fell from 2.18% to 0.99% and error fell from 5.31% to 3.43%. Preserving a frequently wrong decision is a tangible risk. This is an exact table intervention on repair fibers.

**Learned circuits.** A discriminative class-conditioned pair-product circuit scored 77.13% on D0 and 73.63% on synthetic admissions. The existing MLP scored 83.19% and 99.90%. Adding the frozen MLP prediction as another observation gave 82.62% and 99.90%. These accuracy comparisons share development rows, with different training histories. Positive reweighting preserved exact support of ten learned constrained joint PSDDs. Those models encode the independent Boolean label relation explicitly. They were excluded from active selection.

**Four-label acquisition.** The eight historical reason regions define the same candidate pool for all selectors. A train-only circuit estimates disagreement with the frozen neural prediction. Only the four selected labels are used in each repair. The first pilot compared logical coverage, estimated risk and random. Additional controls were run after inspecting those outcomes. This is a separate, previously diagnosed setting from X1.

|Selector|Neural errors / 20 queried|Repaired circuit|Repaired MLP|
|---|---:|---:|---:|
|Continuation, zero queries|—|80.22%|83.04%|
|Random|4|81.96%|81.69%|
|Logical coverage|5|80.34%|83.11%|
|Risk ranking of regions only|7|82.16%|83.26%|
|Risk ranking within regions only|9|83.36%|82.25%|
|Risk at both stages|11|83.77%|83.65%|
|Highest pointwise risk|14|81.76%|83.50%|
|Ordinary uncertainty|12|83.87%|84.90%|

Combined risk beat logical coverage by 1.2 discoveries per four queries [0.4, 2.0] and 3.43 points of circuit accuracy [0.15, 6.69]. Versus random the circuit gain was 1.81 points [−1.81, 5.37]. Ordinary uncertainty had the best mean repaired accuracy on both classifiers. The highest discovery count did not give the best repair. PR12 is a deterministic policy comparison only. No language-model conclusion is warranted.

## Costs and remaining research

Measured elapsed scopes include 4.35 s of acquisition child fitting, 21.02 s of layer trials, 2.30 s for the gate studies, 35.54 s of transfer and diagnostics, and 2.50 s for the initial probabilistic pilots. Costs exclude some parent training, audits, solver follow-ups, and storage. The common model table is deliberately generous to all acquisition policies. Independent field-label costs and low-query black-box settings remain open.

A useful next comparison would learn a feasibility model on sources disjoint from both discovery and evaluation, then charge for every feasibility query. For probabilistic ranking, separate how well the model estimates errors from whether choosing those errors improves a constrained repair. Expand to fresh partitions before drawing conclusions from five correlated development runs.
