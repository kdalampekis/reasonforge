# Can logical feedback make representations more reusable?

**ReasonForge · 13 December 2026 · Internal empirical report**

The largest gain came from providing validated alternative inputs. In LR-08, ordinary training had 41.52% shifted error. Pairing each training context with its nuisance reversal reduced this to 10.86%. With those same pairs available, explicitly separating mechanisms using formal terms did not show an additional primary advantage.

**Four planned contrasts.** Entries are treatment minus control in error percentage points. Negative values favor the treatment. Intervals resample paired parents 10,000 times within the four fixed rules, with 98.75% coverage per contrast as an approximate familywise adjustment.

|Treatment vs control|Difference|Interval|
|---|---:|---:|
|Complete vs separation and invariance|+0.08|−2.46 to +2.38|
|Guided split vs fresh unit|−0.23|−1.64 to +1.21|
|Early vs late formal feedback|+3.95|−0.35 to +7.99|
|Frozen transfer, complete vs separation and invariance|+1.27|−1.76 to +4.49|

All first three outcomes use shifted error. The last averages two new task errors at 12 contexts and 20 updates. Each contrast uses 32 paired parents. No contrast achieved the registered two-point gain with an upper interval below zero. No independent confirmation was triggered. With eight seeds per rule these estimates do not establish equivalence.

**Scientific assessment.** Within this design, the organization of sufficient terms depends strongly on the hidden coordinate system. Timing warrants a qualified observation on complex rules. Neither general prevention nor better future learning has been established. The original formal library and LR-07 gate remain intact.

## 1 · What information cannot be recovered?

For a fixed weighted domain define the floor of representation H as the sum over states of the smaller of the two class masses in that state. A lookup assigning the majority class attains the floor. A linear head may do worse.

If the next representation is a deterministic function of H, its cells are unions of H cells. For nonnegative class masses the minimum of the two sums is at least the sum of the cell minima. Summing over new cells proves **Rmin(H₂) ≥ Rmin(H₁)**. Equivalently, every downstream classifier at H₂ can be composed with the layer and used at H₁. A skip path supplying other information violates the premise. The result compares layers at fixed weights and distribution. Training can change earlier representations.

We rebuilt the distributions and verified the inequality at all 576 LR-07 checkpoints. These are the 96 final-parent averages.

|Distribution|Actual error|Floor 1|Floor 2|Excess over floor 2|
|---|---:|---:|---:|---:|
|All 64 inputs, uniform|19.04%|8.94%|16.10%|2.95 pp|
|Eight held-out contexts, uniform S|24.54%|8.66%|18.49%|6.05 pp|
|Same eight, S wrong 90%|40.85%|7.71%|22.79%|18.06 pp|

The second layer accounts for 84.5% of aggregate uniform error as an unavoidable floor, versus 55.8% under shift. Each optimum can use its own distribution. Excess describes room for an oracle lookup. This does not imply those gains are available from labeled training data.

## 2 · LR-08 · Protecting distinctions

Each of four rules supplied eight parent blocks. Rules are A, A ∨ B, AB ∨ CD and AB ∨ AC ∨ DE. Each seed splits 32 contexts before introducing nuisance S. Biased training uses 24 contexts with 0, 2, 4 or 6 disagreements. The paired arms add the opposite S for the same contexts. Independent target labels are identical within each pair. The remaining eight contexts never enter selection or training.

A six-bit encoder at each of two hidden layers uses hard signs and tanh surrogate gradients. We train for 60 full-batch Adam steps. Every ten updates we select the larger incremental training floor, breaking ties toward layer two. On continuous tanh activations we penalize squared margin deficits below distance one for selected pairs and squared separation of validated S partners. The combined penalty weight is 0.25. This surrogate does not guarantee discrete separation.

The logical arms extract exact sufficient terms from the labeled training restriction. They also separate same-class pairs when neither anchor covers the other with its selected terms. Complete uses all terms. First uses the lowest mask. Shuffling reassigns relations within class. This is supervised structure from partial labels, without access to the complete target formula. It does not certify that learned clusters correspond to true causal mechanisms.

|Arm|Shifted error|Shift floor 1|Shift floor 2|Test S flips|
|---|---:|---:|---:|---:|
|Ordinary|41.52%|8.05%|23.05%|41.80%|
|Paired BCE|10.86%|3.20%|7.11%|1.56%|
|Separation + invariance|11.88%|2.70%|9.77%|2.34%|
|Class clustering|10.55%|4.06%|9.02%|2.34%|
|First|11.80%|3.98%|7.93%|1.56%|
|Complete|11.95%|3.83%|7.38%|2.34%|
|Shuffled|11.37%|1.91%|6.56%|0.39%|

Complete had less second-layer information loss than separation alone but more excess error above that floor. There was no corresponding improvement over shuffled relations.

## 3 · LR-08 · Equal-capacity expansion

All expansion policies share the same paired epoch-20 weights, verified tensor by tensor. Select the layer with the larger training floor increment. This chose layer one in 7 parents and layer two in 25. At that layer compute the downstream decision on the observed training image. Count coordinate occurrences across its minimal sufficient terms. Split the highest-count unit, breaking ties by index, and compare with a random split and a fresh unit at that very layer.

Splits perturb the cloned incoming weights and divide the outgoing contribution equally. A fresh unit has new incoming and outgoing weights. All restart Adam for the final 40 steps. Within each parent all three have 104 parameters for first-layer expansion or 99 for second-layer expansion, compared with 91 before expansion.

|Intervention|Shifted error|Uniform held-out error|Shift floor 2|
|---|---:|---:|---:|
|Guided split|10.20%|10.35%|8.24%|
|Random split|10.16%|10.16%|8.12%|
|Fresh unit|10.43%|9.96%|7.03%|

A small difference versus the fresh unit reverses against the random split. The guided choice does not establish added value. This isolates which unit is split conditional on the shared layer choice. The layer-selection strategy itself has no randomized comparator here. Branch separation, residual paths, specialized modules and head redesign remain untested.

**Scope.** All methods compute the same training relation tables for comparability. Label access is shared among paired policies. Computation and parameter counts across different architecture families are not identical. Ordinary training uses fewer distinct rows. The improvement over ordinary training includes access to verified nuisance variants.

## 4 · LR-09 · Testing prevention directly

Fresh seeds, paired initializations and randomized execution order separate this experiment from the LR-07 predictor screen. Every parent receives all policies. Ten out of 60 steps use the paired data, scheduled first, in the middle, last or every sixth step beginning at zero. Other steps use the biased set. Each schedule has a paired BCE arm and a version adding the complete-term penalty with layer selection refreshed on each intervention. The target relations are fixed from training labels.

|Schedule|Paired BCE|With formal penalty|Change in pp|
|---|---:|---:|---:|
|Early|24.77%|21.76%|−3.01|
|Middle|17.77%|16.60%|−1.17|
|Late|20.27%|17.81%|−2.46|
|Periodic|18.16%|14.80%|−3.36|

Ordinary training scored 38.40%. Early minus late formal error was +3.95 pp. The analogous augmentation difference was +4.49 pp. The difference of differences was −0.55 pp. The primary hypothesis of an early advantage failed.

![Matched schedule differences by rule](timing.png)

Horizontal bars show mean change. Periodic feedback tied augmentation on the first two laws and gained 8.13 and 5.31 pp on the last two. These are secondary contrasts. The formal arm also adds generic separation and invariance. LR-09 lacks a schedule-matched separation-only arm, so this cannot identify a benefit specific to logical structure. More complex laws also change balance and interactions.

## 5 · LR-10 · Does counting reasons measure organization?

For the final fixed-width LR-08 models we compute input reasons across all 64 anchors and reachable second-layer reasons across distinct codes. These full-domain diagnostics occur after fitting. A term is semantically valid here if every covered input has the predicted target label. Survival is the fraction of anchor and literal pairs retaining some term without that literal. Stability is mean term-set Jaccard between epochs 20 and 60. Identical literal masks can survive a prediction change. This is a structural diagnostic.

|Arm|Input terms|Valid terms|Survival|Stability|Hidden terms|Gray terms|
|---|---:|---:|---:|---:|---:|---:|
|Ordinary|2.12|65.6%|73.1%|62.5%|4.52|1.80|
|Paired BCE|1.42|92.9%|78.6%|73.7%|5.18|1.40|
|Separation|1.43|91.9%|78.5%|72.2%|5.43|1.29|
|Complete|1.43|92.7%|78.4%|72.4%|4.91|1.48|
|Shuffled|1.43|92.7%|78.5%|69.2%|4.82|1.47|

Reversing the six coordinates preserved mean multiplicity exactly. Replacing code z by z XOR (z shifted right one bit), with the inverse map before the head, changed the mean in **224 of 224 models**. We verified identical predictions on the cube and identical collision floors.

Gray coding changes the basis in which literal constraints are expressed. It need not preserve the cost of a linear probe. The result is a counterexample to treating coordinate-level multiplicity as an invariant measure of retained information. It does not imply that coordinate choices are irrelevant to future optimization.

## 6 · Future learning and forgetting

Freeze each final encoder. Train fresh linear heads on AB ∨ DE and C XOR E with 4, 12 or 24 nested training contexts and both nuisance variants. Score the same eight held-out contexts at updates 0, 5, 20 and 40. The table gives error at update 20. The last column counts parent-task pairs reaching 80% accuracy at any recorded checkpoint with 12 contexts, including initialization.

|Encoder|4 contexts|12 contexts|24 contexts|Reached 80% / 64|
|---|---:|---:|---:|---:|
|Ordinary|46.58%|48.44%|48.24%|4|
|Paired BCE|46.29%|45.12%|48.05%|9|
|Separation|46.48%|45.61%|49.22%|8|
|Complete|45.90%|46.88%|46.68%|10|
|Shuffled|46.68%|46.78%|46.97%|8|

With 12 contexts the complete encoder averaged 52.83%, 47.75%, 46.88% and 47.36% error over time. At update 20 it improved over separation on AB ∨ DE (38.09% vs 40.82%) and regressed on XOR (55.66% vs 50.39%). The average missed the gate. Sparse checkpoints and many non-crossings preclude a universal sample requirement.

**Sequential adaptation.** Unfreeze the encoder, retain separate heads and train each new task in order for 20 steps with all 24 contexts. Original-task error rose 17.97 pp after both tasks with complete training, 13.67 pp with separation and 10.74 pp with ordinary training. First new task error rose 12.50, 9.38 and 4.30 pp respectively during the second task. Different starting errors limit forgetting comparisons. Task order was fixed.

**Decision.** Preserve the coordinate counterexample, separate distribution-specific floors and report the schedule differences as exploratory. No evidence here warrants a general claim of superior transfer, prevention or plasticity. No independent confirmation or external deployment was initiated.
