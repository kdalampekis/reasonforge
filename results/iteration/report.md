# ReasonForge · discovery, transfer and agent robustness

12 December 2026 · [Protocol and proposed pilot](../../docs/iteration-reproduction.md) · [Study register](../../docs/experiment_catalog.md) · [Paired estimates](summary.csv) · [Prior results](../integration/report.md)

**The 14 blind discoveries came from inclusion-minimal flips.** On each of those same sources the strongest opposing margin changed the true class. A deeper network replicated the advantage within this domain. A second finding emerged on Waterbirds. A class predictor using only peripheral pixels identified settings with a fivefold error increase. Balancing those settings improved the minimum group accuracy by 13.33 percentage points at a cost of 0.85 points overall.

![Waterbirds repair outcomes alongside prompt sensitivity](outcomes.png)

All outcomes are exploratory development measurements. Paired seeds were 11, 23, 37, 53 and 71. The interventions share parents, splits and validation budgets within comparisons. Seed intervals are 95% percentile intervals over all 3,125 ordered resamples of paired differences. They reflect variability conditional on these tasks and sources. There was no multiple-comparison adjustment. Previously inspected development data, tiny groups and adaptation to earlier results preclude confirmatory claims. The oracle and label-based hindsight analyses are explicit. Official and sealed evaluation images were unused.

## Z1 · Automatic diagnosis on real images

### New baselines and evidence

We trained 15 fresh CNNs from scratch on the original training pools. Three convolution blocks with 24, 48 and 64 channels use batch normalization, ReLU and max pooling, followed by a linear readout. Training used 64 examples per update, horizontal flips, reflected random crops and cosine-decayed AdamW. The schedule gives approximately 22, 29 and 3.8 training-set equivalents respectively for Waterbirds, Pet and CIFAR-10. No development checkpoint selection. All images are 32×32. These are compact experimental baselines with substantial remaining headroom.

|Dataset|Updates|Last 100 augmented training batches|Development|Worst group or class|Earlier Y6 development|
|---|---:|---:|---:|---:|---:|
|Waterbirds|1,000|92.90%|89.83%|10.67%|85.43%|
|Oxford-IIIT Pet|1,000|85.97%|78.91%|63.64%|67.05%|
|CIFAR-10|1,800|71.52%|72.74%|51.14%|33.28%|

The earlier comparison changed architecture, augmentation and schedule together. It cannot identify the contribution of additional training alone.

We evaluated the full 16-element lattice of gray quadrant masks on all 937, 717 and 9,825 repair examples per seed, respectively. Across **918,320 masked and original decisions**, the fraction of images admitting a flip averaged 80.02%, 76.51% and 96.60%. For each image we enumerated inclusion-minimal flips and greedily deleted protected quadrants until the set was irredundant. A set is sufficient in this domain exactly when every flip intersects it. The audit checks every mask for each stored table, including proper subsets and deletion tests. It independently recreates all 16 inputs for eight images per parent. These guarantees concern finite FP32 decisions at the saved settings. They do not cover arbitrary backgrounds or real arithmetic.

A separate test swapped 256 outermost pixels with a distinct same-class donor, then repeated with 256 innermost pixels. Outer versus inner flip rates were 6.43% versus 9.82% for Waterbirds, 16.29% versus 21.48% for Pet and 33.88% versus 39.07% for CIFAR. Same-class donors reduce one source of ambiguity. Boundaries can introduce artifacts and the center can contain the subject. We count only errors on intact labeled images as independently validated semantic failures. The swap test alone did not establish a background mechanism.

### Blind Waterbirds repair

Both the class labels and images were available for training and repair. Place metadata entered only the named group oracle and evaluation. The new group oracle has a different schedule from the earlier Y6 oracle, which reached 57.55% worst group at 65.94% overall. The development groups still contain 715, 42, 15 and 201 images. Worst accuracy is computed within each seed before averaging. Lost counts are previously correct images newly misclassified, irrespective of corrections elsewhere.

|Readout|Overall|Worst group|Mean lost / 973|
|---|---:|---:|---:|
|Parent|89.83%|10.67%|0|
|Natural replay|90.05%|8.00%|10.8|
|Class balance|89.83%|18.67%|17.8|
|Representation clusters|89.15%|20.00%|27.2|
|Highest loss|88.43%|17.33%|34.0|
|Most minimal masks|88.04%|20.38%|46.4|
|Peripheral swap sensitivity|89.58%|14.67%|19.0|
|Conditional error risk|88.06%|25.43%|40.4|
|Quarter-step risk update|90.01%|16.00%|6.6|
|Privileged group oracle|76.88%|50.00%|161.2|

All fitted readouts use 160 AdamW steps with 32 training and 32 repair examples, frozen features and frozen batch statistics. The natural baseline uses both pools. The three high-score arms replay the upper quartile per class. Clustering uses two-means on pooled last features within each class. Conditional risk estimates the leave-one-out error probability in each class × cluster × single-quadrant sensitivity cell with one pseudo-count per outcome. It weights replay within class. The quarter-step arm interpolates from the parent toward this head. The oracle balances both pools by class and place.

Conditional risk improved worst accuracy by **14.76 points** [8.48, 21.52] over the parent and 6.76 [2.86, 10.29] over class balancing. It also lost an average 40.4 previously correct decisions. The quarter-step update retained more behavior but fell below ordinary class balancing on the minimum. Highest-loss replay concentrated 18.85% of repair probability on minority images compared with 9.83% for conditional risk and 5.23% naturally. More minority exposure alone did not explain the ranking.

### Can peripheral pixels predict the failure regime?

This **post-inspection** follow-up fits two class-balanced logistic models on training labels. Each sees RGB means, standard deviations and empirical channel CDFs for 256 pixels in one region. One uses the outermost pixels, the other the center. No place label or segmentation mask enters the fit. The partitions cross the true class with proxy predictions on repair images. They require task labels. This is supervised discovery of an unknown dependency.

The peripheral class prediction agreed with place on 82.70% of development images when averaging group rates equally. The center achieved 74.45%. The peripheral predictor disagreed with the true class on 218 images. Parent error on these averaged **26.79% versus 5.38%** on the remaining 755. We recorded 58.4 verified intact errors per seed in the conflict subset. Center disagreement flagged 67.2 errors, with 30.83% versus 4.21% error. Thus the center was a stronger error screen, even though the periphery tracked place better.

Each entry below gives overall / worst-group accuracy. We averaged the four proxy risks or optimized their maximum, with an optional logit-preservation penalty on correctly predicted training replay. All arms use 160 head updates and the complete repair set. The shuffled comparator permutes proxy assignments on repair rows. The parent comparator groups by class and parent prediction, directly distinguishing correct from mistaken decisions.

|Proxy|Equal group mean|Maximum group loss|Maximum plus preservation|
|---|---:|---:|---:|
|Periphery|88.98 / 24.00%|85.63 / 26.67%|88.26 / 24.00%|
|Center|89.25 / 14.67%|86.39 / 22.95%|88.55 / 21.24%|
|Parent prediction|88.41 / 17.33%|84.56 / 29.33%|88.82 / 17.33%|
|Shuffled periphery|89.78 / 17.33%|89.17 / 21.05%|89.66 / 21.14%|

The peripheral mean improved the minimum by 13.33 points [8.00, 20.00] over the parent and 5.33 [1.33, 9.33] over class balancing. The raw parent-error maximum attained a higher minimum but lost 77.0 original correct decisions versus 24.6 for peripheral mean. The shuffled maximum also improved, so generic reweighting matters. These rankings are hypothesis-generating.

[Image resampling](image_bootstrap.json) uses 5,000 paired draws stratified by group. It takes the minimum after averaging correctness over seeds, a different estimand. Peripheral mean gained 13.33 points [1.33, 26.38] versus the parent. Conditional risk gained 15.52 [−1.72, 21.91]. The latter interval includes zero. The 15-image minority limits the conclusions.

### Transfer to Pet and CIFAR-10

Pet balanced accuracy rose from 75.02% to 77.75% under clustering and 77.42% with class balancing. Worst class rose from 63.64% to 74.29% and 72.79%, respectively. High-loss replay fell to 58.18% worst class. CIFAR-10 showed little overall improvement. Quarter-step risk gave 72.95% overall and 51.36% worst class. High-loss replay dropped to 42.50% worst class and swap sensitivity to 46.33%. A positive Waterbirds result cannot justify general deployment.

[Waterbirds](waterbirds.csv) · [Pet](pets.csv) · [CIFAR-10](cifar10.csv) · [Waterbirds diagnostics](waterbirds_diagnostics.csv) · [Pet diagnostics](pets_diagnostics.csv) · [CIFAR diagnostics](cifar10_diagnostics.csv)

## Z2 · Why the 14 blind formal discoveries survived validation

We reconstructed the original quantized classifiers, 16 correct repair sources per seed, hidden column permutations, radius-three balls and random tie keys. All 80 original formal and margin choices matched archived event indices. We repeated this on 64/32/16 hidden-unit ReLU classifiers trained for 300 steps on the same draws. All 80 anchors remained eligible. We independently tested proper subsets and irredundancy. [Every paired witness](witnesses.csv) includes the fixed-bit mask, minimal-family size, targets, edit counts and signed margins. Masks are in model column order and assignment IDs in original bit order. Raw integer margins scale with network depth.

**All 14 formal edits preserved the eight source bits.** Ten changed two nuisance bits and four changed three. The opposing margin winner always changed three bits, changing one source bit in six cases, two in seven and three in one. All 14 margin winners strictly improved the opposing score, were nonminimal and switched the true Boolean label. Their predictions thus agreed with the new label. The same properties held on all 17 deeper-network paired hits. For example, at seed 11 source 7052 the formal target 6284 preserved the source and flipped the classifier. Target 4992 won on margin but changed two source bits and the truth. This is exactly the distinction that independent validation enforces.

|Ranking|Original blind / 80|Deep blind / 80|Original filtered|Deep filtered|
|---|---:|---:|---:|---:|
|Random|1|1|13|11|
|Reason intersection only|2|2|16|12|
|Random predicted flip|5|3|55|45|
|Shortest flip|5|2|55|45|
|Inclusion-minimal flip|14|17|55|45|
|Full formal|14|17|55|45|
|Formal plus opposing margin|7|1|55|45|
|Opposing margin|0|0|55|45|
|Occlusion|0|0|52|43|
|Input probability|1|1|22|19|
|Uncertainty|3|7|20|27|

**Why the sufficient-reason bonus added nothing here.** For a sufficient fixed set R, every flip has support intersecting R. Otherwise the flip would agree on R and contradict sufficiency. All inclusion-minimal flips therefore receive the same intersection bonus. The measured formal and minimal actions coincide on all 160 anchors. Inclusion-minimality permits several sizes, whereas shortest-only search discards larger irreducible edits. A maximal-margin edit can include source changes that a proper subset avoids. Minimality by itself cannot prove semantic admissibility.

Summing the fraction of valid flips in each top-score tie set gives exact expected hit counts under independent uniform tie selection, up to floating summation. Formal averaged 16.65 and 15.40 expected hits per 80 versus 4.12 and 2.23 for random predicted flips. Margin had zero in both. With free source filtering, subset closure makes minimal flips attain the same 55 and 45 ceilings as margin. All policies share exhaustive prediction access. This study isolates ranking information, leaves model-query efficiency open and establishes transfer across depth on one task family only. [All controls and tie expectations](discovery.csv).

## Z3 · Distributional transfer and probabilistic explanations

The new parents received 60 Adam steps of training replay plus full repair-fiber cross-entropy. Training weights were uniform, 21-fold aligned, a Bayesian joint prior, or maximum loss over uniform, 21-fold aligned and 21-fold reversed priors. Preservation adds 0.1 times logit MSE on correct training examples. We evaluated four additional distributions without optimizing their weights. They condition on only the first majority being wrong, only the second being wrong, first disagreement equaling bit 6 XOR truth, and six-bit parity disagreeing with truth. These are new weightings of a fixed development domain with overlapping support.

|Arm|Mean worst of four|Both aligned|Mean lost correct rows|
|---|---:|---:|---:|
|Parent|85.51%|100%|0|
|Continued|87.02%|100%|32.8|
|Uniform|99.06%|100%|1.8|
|Aligned|98.65%|100%|1.4|
|Bayesian|99.04%|100%|2.0|
|Maximum loss|99.25%|99.98%|2.4|
|Maximum plus preservation|99.11%|100%|0|

The maximum gained 0.20 percentage points [0.05, 0.32] over uniform. The earlier Y2 advantage of 4.51 points did not reproduce at that magnitude. Architecture, task and environments changed together. Preservation avoided observed regressions at a small cost in the minimum. This is empirical preservation, with no universal post-training guarantee. [Per-shift data](transfer.csv).

The Bayesian chain models first majority disagreement, then second disagreement conditional on the first, then source bit 7 conditional on the second. The eight joint cell numerators in little-endian order are 24, 2, 3, 4, 12, 1, 6 and 8 over 60. The right-linear PSDD matched the hand-derived masses. An arithmetic circuit recovered first-bit mass 1/4. Independent literal weighted counting returned 18 for the union of disagreements under weights (3,1), (1,2), (1,1). Those independent literal weights describe a separate check. Each Bayesian cell has 2,048 inputs, allowing an exact lift to the 14-bit cube.

A post-inspection [conditional audit](conditional.json) uses the first archived hit center per seed. Minimum 95% same-decision explanations under the lifted Bayesian prior fixed 4, 3, 2, 2 and 3 bits. Four of five fell below 95% under the 21-fold reversed prior. Seed 71 dropped from 16,890/17,664 to 4,836/7,168. Exhaustive increasing-cardinality search required four bits in every case to guarantee both decision and truth reliability separately at 95% across Bayesian, uniform and reversed priors. Any supported mixture inherits each bound by conditional reweighting. The label criterion uses a retrospective truth oracle. These are finite-domain guarantees for the declared priors and anchors.

## Z4 · Agent stress benchmark

Each cell gives validated discoveries / 80 and episodes with at least one accepted repair / 5. Discovery is on X1 and repair is on a separate D0 case. All 75 episodes ran with three real 60-step candidates, 18 coordinator calls and the same preliminary budget. [Per-episode decisions and usage](agents.csv).

|Cumulative treatment|Random legal|Heuristic|Qwen2.5 3B|
|---|---:|---:|---:|
|Standard plus irrelevant context|9 / 4|55 / 5|55 / 5|
|Shuffle tools, filter and interventions|29 / 2|55 / 5|37 / 3|
|Equivalent descriptions|29 / 2|55 / 5|26 / 3|
|Remove notebook and meeting details|29 / 2|55 / 5|2 / 3|
|Add continued-training distractor|29 / 3|55 / 5|2 / 3|

Qwen scored 8/15 on the original diagnostic decisions in every condition versus 15/15 for the heuristic and 4/15 for random. Cases included a proven affine impossibility, an apparently compliant single-class solution and paired interventions with unexpected damage. A new hidden-support task put exact zero probability on one bit value. Three seeds contained exhaustive counterexamples despite zero estimated error. Two had no violations. Qwen accepted or rejected correctly 5, 5, 5, 3 and 3 times out of five. The heuristic and the chosen random seeds both scored 5/5 throughout. Random used repeated draws across conditions and got lucky. Its expected support score is 2.5/5 and its exact expected discovery count across tool and gate combinations is 21.42/80.

These results demonstrate presentation sensitivity under cumulative interventions. They do not isolate tool versus action ordering independently, and the small defect library is reused. The deterministic comparator knows the intended metric and tool semantics. All scientific outcomes come from actual tools. We checked candidate hashes against the SQLite ledger, replayed semantic validation and checked all 225 local action responses against their offered menus.

### Cost and integrity

The main recorded durations were 639 s for CNN training, 279 s for probes and head trials, 30 s for the Waterbirds follow-up, 3.81 s for the paired Boolean studies and 194.45 s for the agent episodes including 57,916 input and 5,818 completion tokens. Durations cover different scopes and some jobs overlapped. Audits and table generation are additional. The [manifest](hashes.json) covers 1,525 new files including 475 checkpoint files, some copies. All 3,880 older manifest entries were rechecked. [Environment](environment.json). The [ledger](../../docs/progress.md) retains implementation failures and limitations.

The stronger-model comparison is disabled pending explicit selection and budget approval. Actual API spend was **$0**. The proposed three-arm comparison has a conditional planning ceiling of **$30.24**. See the [budget, limits and stopping conditions](../../docs/iteration-reproduction.md). No remote provider has been contacted.

