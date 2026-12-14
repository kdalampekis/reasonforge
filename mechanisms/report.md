# Do complete reasons help networks learn alternative mechanisms?

**ReasonForge · LR-11 · 13 December 2026 · Internal research report**

**The proposed advantage did not survive the matched comparison.** Across targets with three, four or eight positive prime implicants, periodic complete feedback achieved 15.15% strong-shift error. Separation and invariance alone reached 15.02%. The additional logical relations changed the training objective but had little average effect on this endpoint.

![Error and worst exclusive accuracy by positive prime count](complexity.png)

**A useful distinction.** Complete feedback improved on augmentation by 1.92 percentage points. The conventional combination already improved on augmentation by 2.05 points. The earlier LR-09 result motivated this comparison. The architecture, tasks and evaluation distribution changed, so these estimates cannot decompose the original four numerical results.

**What remains uncertain.** Worst-mechanism accuracy and the fraction of mechanisms reaching 80% moved in a favorable direction with wide intervals. The mean accuracy of exclusive regions moved slightly against complete feedback. Neither superior coverage nor a causal role of logical complexity is established.

E01 and E02 covered 50 new target tables and 800 training runs. E03 covered 30 further tables and 720 runs for qualifying semantic controls and matched augmentation. The primary screen failed. No visual or external campaign followed.

## 1 · Exact mechanisms and their limits

The semantic cube has eight variables. A ninth bit S supplies zero, one, two, four or eight redundant input channels. Remaining channels are constant. Physical input width is always 16. The copies share one value. Independent nuisance sources and impossible assignments to the copies are outside the experiment.

A target uses a shared random polarity per feature and incomparable conjunctions. We count **distinct positive prime implicants** as legitimate mechanisms. For each of the 512 semantic and nuisance assignments we evaluate truth and the learned classifier. For each of the 3⁹ partial assignments we compute which decisions occur among its completions. A term for class c is prime iff only c occurs and dropping any specified literal admits the other class. Any further deletion enlarges the region, so these immediate tests suffice for a universal guarantee. This argument would not justify one-step minimality for arbitrary edits.

The independent packed-bit audit repeated the cube tests for both signs of all 80 ground truths and 1,520 final classifiers. It found 80,173 learned primes counting each model separately. The positive truth primes agree with the generator supports. This check would catch redundant DNF terms. At a specific input the applicable primes describe sufficient alternatives. A collection of positive truth primes need not correspond one-to-one to neural pathways.

**Design support.** Ten blocks per count in E02. Literal widths span one through five. Mean pairwise support Jaccard within a task ranged from zero to two thirds. No eight-term high-overlap or disjoint cell was forced. At eight bits, feasibility of support combinations is constrained. The target prevalence ranges from 3.1% to 68.4%. Training reached class balance in 83 of 100 task-budget cells. The evaluator gives each class equal mass for the primary analysis.

Counts, width, rarity, shortcut copies and inherent difficulty are not orthogonal. Polarities and permutations can give distinct truth tables with equivalent structure. Generalization to a population of independent task types is unproven.

## 2 · Matched interventions

Each task uses nested budgets of 32 and 64 labeled semantic contexts, with one biased S value per context and roughly 90% agreement with truth. We reserve at least one witness per exclusive mechanism and one for overlap where available. The truth generator controls sampling for all policies. It supplies no hidden term identities to the loss. Inputs outside each training subset enter evaluation only.

All arms start at identical weights per block. Two 12-unit binary layers use tanh surrogate gradients and a linear output head. Adam runs 60 full-batch steps at 0.03 without resets. Every sixth step beginning at zero all arms except ordinary see the same nuisance pairs with unchanged labels. Ordinary receives the biased batch throughout.

- **Separation** penalizes squared deficits below unit Euclidean distance for opposite labels on the tanh surrogate.
- **Invariance** penalizes mean squared distance between validated S partners.
- **Combined** includes both terms. Each carries weight 0.25. The selected layer has greater incremental cross-class collision error on the current paired batch, with ties assigned to layer two.
- **Complete** expands the separation mask to same-label pairs outside each other's anchored stable regions. First uses just the first prime in numeric mask order. Shuffled reassigns complete relations within class.

For each training anchor, exact prime masks hit every difference set to oppositely labeled training contexts. The complete region is the union of the corresponding cubes. Both S variants are available, so minimal terms need no nuisance literal. These are **training-label reasons**. They can be false beyond the known domain. Full-cube target and learned reasons are used only for auditing.

Complete added on average 13.10% of ordered pair positions beyond the opposite-class mask. Its mask differed from first on 12.10% of positions. Only five of 100 cells had identical first and complete masks. The margin loss averages over its active pairs, so expansion also reweights the original pairs. This tests a particular use of the information. No tuning or alternative loss followed.

## 3 · Primary results

Shifted error weights S disagreement at 60%, 75% or 90%, uniformly within each held-out class. Results below average budgets within each block and blocks equally. Negative differences favor complete over combined.

|Positive primes|Augmentation|Combined|Complete|Difference in pp|
|---|---:|---:|---:|---:|
|1|2.87%|2.16%|2.27%|+0.10|
|2|15.26%|14.31%|14.75%|+0.44|
|3|13.12%|12.82%|12.69%|−0.13|
|4|14.20%|12.24%|13.33%|+1.09|
|8|23.90%|20.01%|19.45%|−0.56|

For three or more mechanisms, complete won 15 blocks, tied one and lost 14. The primary error difference was **+0.13 pp** with a 97.5% paired interval of **−0.57 to +1.02**. Subtracting the one-mechanism difference gave **+0.03 pp** with interval **−0.84 to +1.06**. Both contrasts required at least a two-point gain and an upper bound below zero. Neither passed.

|Arm, ≥3 mechanisms|Mild|Moderate|Strong|
|---|---:|---:|---:|
|Ordinary|31.70%|38.03%|44.37%|
|Augmentation|15.00%|16.04%|17.07%|
|Separation|15.44%|16.53%|17.63%|
|Invariance|14.16%|14.52%|14.87%|
|Combined|14.26%|14.64%|15.02%|
|Shuffled|14.66%|15.08%|15.51%|
|First|14.06%|14.46%|14.86%|
|Complete|14.38%|14.77%|15.15%|

The analysis uses 10,000 paired bootstrap draws of whole task blocks within count. Budgets, arms, witnesses and checkpoints are dependent. Only ten blocks inform each count. The gate concerns these finite tasks and the specified loss. It cannot rule out smaller effects or effects under other representations.

## 4 · Which mechanisms survive?

For each truth prime we score unseen contexts satisfying only that prime. The strong-shift accuracy of these exclusive regions determines the within-task mean, minimum and fraction reaching 80%. Shared accuracy pools unseen positives satisfying at least two primes, omitting tasks without such contexts. Each task-budget cell has equal weight in the applicable comparison.

|Arm, ≥3 mechanisms|Exclusive mean|Worst|Covered|Shared|S flips|
|---|---:|---:|---:|---:|---:|
|Ordinary|46.1%|24.9%|21.9%|70.7%|40.4%|
|Augmentation|76.5%|47.3%|57.2%|95.4%|7.2%|
|Separation|76.9%|48.2%|57.8%|97.1%|7.6%|
|Invariance|80.3%|48.5%|64.0%|98.2%|4.1%|
|Combined|81.0%|51.3%|63.6%|98.2%|4.1%|
|Shuffled|79.4%|52.7%|63.5%|97.8%|3.8%|
|First|80.6%|53.5%|64.1%|98.1%|3.8%|
|Complete|80.5%|53.4%|66.0%|98.2%|3.8%|

Complete minus combined was +2.09 pp on worst accuracy (95% interval −1.97 to +6.29), +2.43 on coverage (−2.15 to +7.43) and −0.48 on exclusive mean (−2.75 to +1.64). Some exclusive cells contain a single test context. Worst accuracy is sensitive to that sparsity.

**False reasons.** A model prime is false relative to truth if any completion has a different true label. The mean fraction across both signs was 36.28% for complete and 37.93% for combined. Difference −1.65 pp (−3.38 to −0.07). This is an exploratory, unadjusted comparison among many endpoints. The model's own guarantee remains valid.

**Retention.** Of exclusive regions reaching 80% at update 30, complete retained 127/137 and combined 126/136 at update 60. These are different eligible sets during ongoing training. There was no separate retraining campaign.

## 5 · Rare exposure and timing

In odd multimechanism blocks the first term received at most one exclusive training context. To compare budgets fairly, this secondary analysis scores both fitted models on the same complement of the larger training set. Each entry is exclusive accuracy under strong shift.

|Method|32 labels|64 labels|Rare 32|Rare 64|
|---|---:|---:|---:|---:|
|Augmentation|74.24%|78.43%|63.81%|53.99%|
|Combined|77.05%|83.57%|62.95%|66.06%|
|First|77.29%|82.76%|66.38%|58.89%|
|Complete|77.81%|82.27%|64.14%|64.40%|

The rare columns describe the designated term in 15 tasks with ≥3 primes. Its exclusive exposure stays at one. Other examples increase. No reliable rare-mechanism rescue follows. The design estimates two points on a learning curve rather than the sample size needed to master any one mechanism.

**E03.** Invariance and combined passed the timing screen against augmentation in E02, with gains of 2.20 and 2.05 pp. No structural policy qualified against combined. The new timing sample uses 30 different functions with ≥3 primes, both budgets, ten paired updates per arm. All other updates are biased.

|Schedule|Augmentation|Invariance|Combined|
|---|---:|---:|---:|
|Early, steps 0–9|32.59%|31.63%|31.17%|
|Middle, steps 25–34|28.25%|26.77%|26.65%|
|Late, steps 50–59|17.62%|17.36%|17.67%|
|Periodic, every sixth|15.14%|14.66%|14.48%|

Periodic had the lowest sample mean in all three arms. Its combined advantage over matched augmentation fell to 0.66 pp (95% interval −0.72 to +2.45 for gain). Invariance gained 0.48 pp (−0.75 to +2.07). Neither repeated the initial two-point estimate. These screens and schedule comparisons are exploratory. The number of biased updates following the final intervention varies by schedule.

## 6 · Scientific disposition

**Decision.** No synthetic confirmation of an additional two-point benefit from the complete-term relations, either directly or through the planned interaction. No reason-based method qualified for fresh versus frozen explanations. That question remains untested. No image training, external validation, public release or follow-on campaign was started.

**What can be defended.** The ground-truth mechanism census exposes a large gap between performance on shared positives and performance on the weakest exclusive region. A model can appear accurate where several reasons apply and still miss an individual alternative. Performance on overlaps cannot stand in for acquisition of every mechanism. These are behavioral measurements. Correct classification on a region alone cannot identify an internal algorithm.

**What cannot be defended.** The study does not demonstrate that complete reasons generally improve learning, or that all formal information is useless. It tests a relation mask extracted from restricted labels, not an adaptive reconstruction of the classifier's evolving mechanisms. The shared polarity restriction, small binary architecture, dependent nuisance copies and fixed sampling scheme limit extrapolation.

### Question for Professor Darwiche

Two training contexts can lie outside each other's anchored regions because the available labels are sparse or because their mechanisms genuinely differ. Under what assumptions can a complete reason distinguish those cases cheaply enough to guide learning? The present rule treats separation as useful in both cases. The empirical comparison offers no general justification for that assumption.

### Evidence

protocol.md and timing.md contain the locked decisions. gate.csv contains every progression estimate. scores.csv and regions.csv give the main outcomes. fixed.tsv aligns test contexts across budgets. timing_scores.csv and timing_regions.csv preserve the second stage. reproduction.md describes independent enumeration, checkpoint replay and the local archive.
