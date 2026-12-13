# ReasonForge · what minimality buys and what survives repair

12 December 2026 · [Reproduction and paid pilot](../../docs/depth-reproduction.md) · [79-family register](../../docs/experiment_catalog.md) · [Paired intervals](summary.csv) · [Prior findings](../iteration/report.md)

**Minimality helped beyond matching the number of edited bits, most clearly on the deeper classifiers.** That advantage narrowed or disappeared at later stages. A probability model found more intact image errors per review budget on all three datasets, yet its repair degraded CIFAR-10. The local specialist agents lost discoveries when they changed strategy after feedback.

All experiments extend Z1–Z4. They share historical development sources and the paired seeds 11, 23, 37, 53, 71. All intervals below are exploratory 95% percentile intervals over all 3,125 ordered resamples of the five paired seeds unless labeled as image resampling. No multiplicity adjustment. Reused development data, repeated model tasks and adaptive follow-ups limit generalization. No official evaluation or sealed data entered fitting, selection or scoring.

![Minimality and matched sparsity alongside subsequent repairs](outcomes.png)

## Z2 · discovery and independent validation

We used 16 correctly predicted sources from each parent. The 14-bit inputs have eight source bits and two nuisance triples in hidden permuted columns. A hit requires a decision flip and unchanged source identity, a stricter requirement than unchanged Boolean truth. The independent verifier reconstructs truth, source and the quantized network prediction. Only validated failures can enter training. Rankings receive no semantic validity information. Each primary attempt costs one validation even when the proposed edit is invalid.

|Blind policy|Original hits / 80|Deeper hits / 80|Mean edited bits, original / deep|
|---|---:|---:|---:|
|Inclusion-minimal, radius three|14|17|2.51 / 2.41|
|Random predicted flip at matched size|9|5|2.51 / 2.41|
|Inclusion-minimal, entire cube|16|16|3.16 / 3.14|
|Global minimum cardinality|5|2|1.88 / 1.56|
|Global minimum weighted cost|1|0|1.88 / 1.56|
|Most probable local minimal flip|10|16|2.44 / 2.36|
|Minimum overlap with sufficient sets|3|2|1.96 / 1.62|
|Random predicted flip, radius three|5|3|2.92 / 2.90|
|Random nonidentity edit|1|1|2.77 / 2.77|
|Exact opposing margin at L0 budgets 1, 2, 3|0 at each|0 at each|1, 2, 3|
|Gradient score at L0 budgets 1, 2, 3|0 at each|0 at each|1, 2, 3|

The paired advantage over size matching was 1.0 hits per 16 [−0.6, 2.6] for original and 2.4 [2.0, 2.8] for deeper networks. Shared random keys couple the matched draw with the chosen minimal flip. We also integrated over fresh uniform ties. For each length k, multiply its frequency among minimal flips by its valid fraction among all k-bit flips, then sum over k and sources. Expected hit counts were **6.73 and 3.22** for this size-matched policy versus **16.65 and 15.40** for minimality. One original source had no local flip and contributes zero. The matched_integral column in [proposals](discoveries.csv) records this calculation. The hits_expected column instead conditions on the selected size for that arm.

Global positive cost is the sum of one plus absolute training log odds per modified bit. Probability ranks by smoothed product Bernoulli input mass. Neither model represents real-world edit feasibility. Exact margin maximization considered every nonempty edit up to each budget. The gradient control maximizes the first-order cross-entropy change from FP32 gradients over the same choices and checks final predictions in deployed arithmetic. At budget three these controls flipped 79/80 and 78/80 original decisions, and 80/80 and 75/80 deeper decisions respectively. Every flip failed same-source validation. Local minimality preserved truth on 29 and 33 flips respectively, including source-changing cases. This supports a domain-specific selection effect. A formal certificate does not confer semantic validity.

### Exact full-cube duality

Let F contain the XOR supports flipping a fixed decision. A fixed set R is sufficient exactly when no F member fits inside its complement. Thus it hits every inclusion-minimal flip, and the inclusion-minimal sufficient reasons are the minimal hitting sets. Taking minimal hitting sets again recovers the minimal flips. Indeed, if an edit contains no flip, its complement hits all flips and contains a minimal reason disjoint from that edit. Conversely a superset of a flip intersects every reason. This statement concerns the upward closure of flip supports. An actual neural decision need not be monotone in the edited bits.

A Boolean subset transform computes the closure in O(n 2^n) time and O(2^n) space. The independent audit reconstructed the closures from the recorded antichains, checked deletion witnesses and matched minimum logical cardinalities on all 160 full cubes. The hybrid minimized the sum of intersection sizes over all minimal sufficient sets, which biased it toward short edits. [Full certificates](certificates.json) use permuted model-bit masks for flips and sufficient sets, original coordinates for conditional criteria, and original row IDs for sources.

## Z2–Z3 · from validated examples to repair

We isolated proposal generation, semantic checks, prioritization, objective choice, neural optimization and behavioral replay. All 600 branches start from one of ten parents. Each uses 40 AdamW updates with the same replay of 128 training draws per step. The mean objective adds cross-entropy over the entire selected error set. Maximum uses the largest individual error loss. Preservation adds 0.1 times logit MSE on correctly predicted training replay. Empty sets revert to continuation. These are fixed-budget interventions. The independent development criterion below requires both nuisance majorities reversed.

|Acquisition or priority, mean objective|Original shifted accuracy|Deeper shifted accuracy|
|---|---:|---:|
|Continuation|42.72%|59.53%|
|Local minimal|49.90%|66.81%|
|Size matched|49.83%|56.35%|
|Global minimum cardinality|44.56%|57.79%|
|Global inclusion-minimal|51.86%|64.63%|
|Most probable local minimal|43.82%|58.97%|
|All validated alternatives|52.48%|71.10%|
|First four from pool|50.74%|68.19%|
|Four most probable|48.41%|61.40%|
|Four largest opposing margins|52.50%|65.93%|

Holding the objective fixed, minimality gained 7.18 points [2.03, 12.33] and 7.28 [2.87, 10.66] over continuation. Relative to size-matched flips the gains were only 0.07 [−7.55, 7.70] and 10.47 [7.94, 13.02]. Example counts differ here. A stronger discovery score alone does not predict repair quality.

Enumerating up to four local minima per source cost **316 and 317 validations**, yielding 63 valid examples on each architecture and covering 37 and 36 distinct source-seed pairs respectively. Exhaustive local enumeration had 265 and 177 valid minima across 55 and 45 reachable pairs. The pool therefore buys coverage at a higher cost. Selecting four per parent holds example count fixed while changing prioritization. Opposing margin was useful for ranking already validated examples on the original parents even though it failed in blind acquisition.

|Identical alternative pools|Shifted original / deep|Aligned original / deep|Mean intact logical reasons retained out of 32|
|---|---:|---:|---:|
|Mean loss|52.48 / 71.10%|99.63 / 99.78%|17.8 / 22.2|
|Maximum example loss|46.96 / 66.00%|100 / 100%|23.6 / 22.6|
|Mean plus preservation|54.09 / 71.54%|99.90 / 100%|20.0 / 21.4|

Preservation improved shift over mean by 1.62 points [0.05, 3.36] and 0.44 [−1.67, 2.65]. Deep maximum and mean both corrected every pooled example, yet their shifted accuracy differed by 5.10 points. The audit checks every completion of 32 training-anchor reasons per parent whose labels are constant under the independent formula. Logit preservation did not guarantee retaining these reasons. [Per-branch measurements and evidence hashes](repairs.csv).

## Z3 · support, reliability and model strength

A separate [60-step full-fiber comparison](fibers.csv) reuses the exact earlier deep runs and executes the same protocol on original parents. The minimum is over four previously defined single-reversal, nuisance and parity environments. Optimization uses uniform, aligned and reversed losses on repair rows. Bayesian weighting uses the existing three-node conditional chain. Preservation penalizes changes to correct training logits.

|Worst development accuracy|Original|Deep|
|---|---:|---:|
|Parent|77.61%|85.51%|
|Uniform repair|94.25%|99.06%|
|Aligned repair|91.81%|98.65%|
|Bayesian repair|94.00%|99.04%|
|Maximum environment loss|94.15%|99.25%|
|Maximum plus preservation|94.17%|99.11%|

The maximum-minus-uniform difference was −0.10 points [−0.47, 0.22] and +0.20 [0.05, 0.32]. The deeper classifier left less headroom. The shallower one also showed no large advantage on this same task. These controls weaken a depth-only explanation of the earlier 4.51-point Y2 improvement on a different problem.

### Reliability census

For every anchor we computed exact masses under the Bayesian prior, uniform, 21-fold reversed and strict reversal. Subset sums over the free bits give denominators, retained-decision counts and true-label counts for every conjunction. Ties use ascending original bit masks. The dual requirement is two separate 95% inequalities, not a 95% probability of the intersection. Any mixture conditional is an average of supported component conditionals weighted by component weight times evidence mass. Hence checking endpoints suffices wherever the mixture has positive evidence.

|Minimum-cardinality criterion|Mean bits original / deep|Mean worst supported decision probability|
|---|---:|---:|
|Logical decision retention|4.95 / 4.48|100 / 100%|
|Bayesian decision ≥95%|3.04 / 2.59|71.75 / 79.55%|
|Robust decision ≥95%|3.99 / 3.76|97.78 / 97.98%|
|Robust decision and truth ≥95% each|3.99 / 3.76|97.78 / 97.98%|

Single-prior retention failed to transfer at 79/80 anchors in each architecture. All 160 selected robust decision reasons also satisfied the truth threshold under the supported environments. This coincidence does not establish equivalence of the criteria.

**Zero evidence changed the conclusion.** Strict reversal assigned zero mass to 67 original and 41 deeper selected robust reasons. These endpoint conditionals are undefined. The [post-inspection search](support.json) required positive support in every environment. It found feasible alternatives or retained reasons for 58 original and 69 deep anchors. The remaining **22 and 11** were infeasible across all 16,384 conjunctions per anchor. Truth-based analysis is retrospective. [All original criteria](criteria.csv).

## Z1 · blind image selection and repair

Fifteen fixed CNNs received no place metadata or ground-truth segmentation for selection. Within each repair pool, 256 images estimated the association between intervention sensitivity and intact classification errors. Another 256 measured ranking and supplied labels for readout repair. We tested predicted-class contribution masks and their complements, three-pixel translation, blur, grayscale, border replacement, dimming and a central patch. The mask selects the four highest-contributing cells of the last 4×4 feature grid. This is weak localization. On Oxford training-pool trimaps its foreground intersection over union was **22.07%**, versus 46.55% for an equal-area center square, excluding ambiguous pixels. It is a poor semantic segmenter.

For the first 32 images per parent, all 256 combinations in a fixed operator order gave 122,880 measured decisions. Mask space has exact minimal flips, deletion-sufficient sets and minimum 95% retention explanations under an independent 0.1 switch probability. We verified counts using Bayesian conversion, weighted model counting and direct integer sums. The order matters because edits can overwrite each other. Single-switch screening missed a flip available in combinations on 48.13% of all Waterbirds images in this subset, 27.50% of Pet and 10.00% of CIFAR-10. These interactions may reflect artifacts. No semantic guarantee attaches to edited images.

The posterior arm learns a smoothed joint PSDD over eight single-switch flip flags and an intact-error bit on the first half. Arithmetic-circuit conditional scores matched direct counts. Other scores use the selected operator's probability displacement or maximum hidden-representation cosine displacement. The top 64 errors below refer to independent ranking on intact second-half images. Repair samples the whole second half by score within class, so it uses additional label access.

|Mean real errors in 64 reviewed images|Random expectation|Selected operator|Representation|Posterior|
|---|---:|---:|---:|---:|
|Waterbirds|6.30|13.2|3.0|16.2|
|Pet|14.15|20.0|18.2|24.0|
|CIFAR-10|16.40|24.4|20.8|27.2|

The Waterbirds selector chose lighting twice, then patch, color and the salient region once each. It did not consistently isolate background. The discovered ranking is useful for review but cannot identify a unique causal mechanism.

|160-step readout, overall / worst accuracy|Waterbirds groups|Pet classes|CIFAR-10 classes|
|---|---:|---:|---:|
|Parent|89.83 / 10.67%|78.91 / 63.64%|72.74 / 51.14%|
|Class balancing|89.68 / 17.24%|78.80 / 71.94%|72.08 / 50.03%|
|Selected operator|89.78 / 16.76%|78.83 / 69.17%|71.73 / 49.87%|
|Representation|89.33 / 19.43%|78.83 / 70.83%|72.08 / 49.30%|
|Posterior|89.66 / 20.00%|78.70 / 67.83%|71.64 / 48.23%|
|Quarter posterior update|90.20 / 12.00%|79.40 / 65.06%|72.81 / 50.97%|

Waterbirds posterior improved the minimum by 9.33 points [1.33, 18.67] over parent and 2.76 [0.10, 5.43] over class balancing. The 5,000 stratified paired image resamples gave +9.33 [1.33, 17.33] relative to parent when taking the minimum after seed averaging. Only 15 development images belong to the smallest group. The previous peripheral proxy and privileged oracle achieved 24% and 50% minimum with different replay pools. They remain separate historical comparisons. [Diagnostics](masks.csv) · [Readouts](vision.csv) · [Image intervals](waterbirds_ci.json).

## Z4 · adaptive tools and presentation

The local factorial independently crossed tool order, intervention order and equivalent wording in eight cells per seed. The non-default orders use distinct seeded permutations. Irrelevant context was absent and the continued-training distractor stayed available. After eight proposals the policy saw observed validity and hit counts, then selected a second acquisition rule for eight fresh sources. The initial proposal tool also computes the counterfactual repeat on those sources, hidden from the policy. Probability evidence enters via the probability ranking option and the later zero-support diagnostic. The second choice receives counts only. Three further diagnoses include affine infeasibility, degeneracy and competing interventions. Three adaptive X6 selections train actual 60-step branches and receive tool results. Acquisition and X6 repair remain separate tasks.

|40 paired episodes per arm|Hits / 640|Correct diagnoses / 160|Episodes with accepted repair / 40|
|---|---:|---:|---:|
|Random legal|192|72|24|
|Deterministic heuristic|440|160|40|
|Single Qwen2.5 3B|66|104|28|

Changing tool order shifted generalist discovery by +3.3 hits per 16 [0, 7.7]. Wording changed it by +1.1 [0, 3.3]. Intervention order had zero acquisition effect as expected and changed acceptance by +0.20 [0, 0.60]. The generalist repeated its original rule in all 40 episodes. Random switching lost 68 hits against repeating its first rule.

At baseline presentation only, the single agent, role prompts and roles with memory found 0, 30 and 48 hits per 80, and accepted repairs in 3, 5 and 5 of five episodes. All five specialist episodes switched from filtered opposing margin to blind opposing margin after round one. This lost **25 hits** relative to retaining the initial rule. Memory switched twice and lost seven. Its apparent advantage here reflects fewer harmful switches. The heuristic found 55 and accepted all five. The role comparison uses the same local model, one presentation and repeated tasks. [Decisions and token counts](adaptation.csv).

## Verification and cost

Completed 130 episodes, 390 X6 training branches and 450 loopback model requests. The local server reported 123,880 input and 11,896 generated tokens. Recorded durations were 342.2 s for episodes, 162.0 s for image studies and 44.5 s for Boolean discovery and repair, excluding later audit scripts. Jobs overlapped. The [new manifest](hashes.json) includes 2,980 files and 1,130 checkpoint files, including copied states. All new entries and 5,405 older entries matched on verification. [Environment](environment.json).

Replay checked archived inputs, 600 sparse-repair branches, both full-fiber comparisons, all stored intervention mask tables, readout predictions, action menus, history, acquisition evidence, SQLite rankings and checkpoint hashes. Image mask verification is conditional on stored FP32 outputs. It does not constitute end-to-end independent verification of the CNN. Paid spend was $0. The [two-stage proposal](../../docs/depth-reproduction.md) remains disabled pending owner approval.

