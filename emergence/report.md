# When does a shortcut emerge?

**ReasonForge · LR-07 · 13 December 2026**

An early warning based on minimal decision reversals did not reliably predict which networks would fail under distribution shift. Training accuracy approached 100% while shifted error remained at 40.8%. Yet the average shortcut signal was already large at initialization. A detected dependency can predate learning.

![Training, shift and loss of semantic information](trajectory.png)

The horizontal spacing indexes checkpoints. Shifted error uses separate semantic contexts. Collision floors use the full uniform cube. They cannot be subtracted from shifted error.

**Disposition.** E01–E04 and the controlled redundancy analysis are complete. Both samples failed the E05 eligibility criterion. No early intervention was trained. Whether earlier feedback prevents harmful mechanisms remains open.

**Main finding.** The second layer often discarded information needed to classify the complete input cube correctly. A downstream head cannot recover distinctions erased by exact collisions. This is a finite result on hard binary networks. The architecture makes collisions particularly likely.

## 1 · A finite representation experiment

We trained 96 double-precision networks. Inputs comprise five semantic bits and nuisance S. The four target functions are A, A ∨ B, AB ∨ CD and AB ∨ AC ∨ DE. Juxtaposition denotes AND. The target generator supplies labels. No logical formula enters the network, optimizer or reason extractor.

Each parent receives 24 of 32 randomly permuted contexts, one S value per context. S disagrees with truth on 0, 2, 4 or 6 training contexts. For each law 12 development and 12 replication seeds balance those counts. Eight remaining contexts per parent are evaluated at both S values, weighting disagreement with truth at 90%. A change to S always preserves the target by exhaustive verification. No evaluation row enters training. Samples share laws and can share contexts across networks.

Two width-six hidden layers emit exact −1 or +1 values with a tanh surrogate derivative. A linear head uses strict positivity. Full-batch Adam ran 60 updates at 0.03. Each stored model was reloaded and its downstream maps exhaustively evaluated over all 64 states. This architecture avoids rounding real activations into artificial collisions. Its behavior need not transfer to continuous networks.

**Three domains.** At the same distinct training anchors we compute explanations on observed training states, every state reached by some Boolean input, and all binary codes accepted by the downstream function. The final domain includes unreachable states. There is no claim about arbitrary real-valued activations.

For anchor h and domain D collect changed-coordinate masks h XOR z for every z in D with opposite prediction. Inclusion-minimal masks give reversal witnesses and the dual clauses requiring at least one matching literal per mask. Minimal hitting sets give sufficient terms. Their disjunction is the complete reason relative to D. We check both forms and independently enumerate minimal sets. An omitted state is outside the contract. The resulting formula need not equal the decision at all non-anchor states.

## 2 · The early warning did not replicate strongly enough

For each training context we flip S alone. A changed output proves a singleton minimal contrast at that anchor. We use the proportion of changed outputs at epoch 10 to predict final shifted error. This simple signal can also be computed by direct paired queries. Its predictive value would not by itself establish an advantage for extracting complete reasons.

|Epoch|Train accuracy|Shifted error|S flips|Parents with a flip|Layer 1 floor|Layer 2 floor|
|---|---:|---:|---:|---:|---:|---:|
|0|50.7%|48.5%|30.9%|94|14.8%|21.6%|
|1|66.5%|46.7%|32.5%|96|14.5%|21.0%|
|5|90.5%|48.1%|36.9%|96|10.7%|16.3%|
|10|96.7%|45.9%|36.3%|93|8.5%|14.3%|
|20|99.4%|42.3%|33.9%|94|7.9%|14.7%|
|60|99.9%|40.8%|34.3%|91|8.9%|16.1%|

**Gate.** Correlate ranks centered within law, pooling all four laws. Require ≥0.50, a lead of ≥0.10 over training accuracy and positive coefficients in at least three laws in each sample.

|Sample|Signal|95% interval|Train accuracy predictor|Lead interval|Positive laws|
|---|---:|---:|---:|---:|---:|
|Development|0.361|0.074 to 0.589|0.076|−0.089 to 0.628|4/4|
|Replication|0.216|−0.078 to 0.482|0.341|−0.519 to 0.281|3/4|

Intervals use 5,000 paired parent bootstrap draws within law, reranking each time. With 12 parents per law per sample they are descriptive. The third law reversed sign in replication. The early score did not meet the absolute criterion in either sample. No checkpoint substitution.

## 3 · Retention, utilization and redundancy

For each hidden state count the two target classes among all preimages. Summing the smaller count per state and dividing by 64 gives the exact minimum uniform error of any deterministic downstream lookup. Every output must sacrifice at least the minority. Choosing the majority attains the bound. A restricted neural head may do worse.

At completion **76/96** first layers and **89/96** second layers had a positive floor. Uniform error averaged 19.0%. Its excess over the lookup floor was 10.1 and 2.9 percentage points respectively. In 15 and 2 networks the corresponding layer retained the entire target despite final mistakes. Between epochs 10 and 60, six first layers and five second layers went from zero floor to positive. At initialization all already had a positive floor. Information loss can recede and recur.

A nuisance flip changed 74.4% of first-layer states and 42.5% of second-layer states at completion. On 62.4% and 23.8% of cube inputs the respective state changed both under S and under some single semantic edit that changes truth. Co-sensitivity cannot date a causal merger of mechanisms. In 85 parents the second layer reached more than two states, so at least one binary decision had multiple internal realizations.

|Truth|Multiple terms in truth|Multiple terms in learned input reason|Additional coverage|Mean term overlap|
|---|---:|---:|---:|---:|
|A|0%|52.1%|10.3%|28.7%|
|A ∨ B|25%|64.9%|12.8%|31.0%|
|AB ∨ CD|37.5%|64.1%|12.6%|40.7%|
|AB ∨ AC ∨ DE|40.6%|64.6%|13.3%|39.8%|

Truth uses all anchors. Learned summaries use training anchors and the full input cube. Additional coverage is union mass beyond the first term under uniform input. Overlap averages pairwise literal Jaccard on multi-term anchors, then available parent means. Complexity and target balance also vary. These comparisons cannot isolate a causal redundancy effect. Even the simplest rule generated many learned alternatives.

## 4 · What the domain changes

|Final layer and domain|Mean states|Terms per anchor|Mean term length|
|---|---:|---:|---:|
|First observed|5.77|4.74|1.16|
|First reachable|15.75|5.33|1.82|
|First full|64|7.26|2.92|
|Second observed|2.22|5.84|1.01|
|Second reachable|4.83|4.94|1.17|
|Second full|64|12.14|3.23|

A very small reachable set can yield many short sufficient descriptions because coordinates agree redundantly on that set. Counts of explanations do not count independent mechanisms.

**Interchange test.** Pair each training input with its S-flipped partner. On 791 discordant pairs from 91 parents, copy donor coordinates into the original state and evaluate the exact downstream function. Union means all coordinates appearing in any sufficient term of the recipient on its reachable domain. This is a patch heuristic, distinct from evaluating the disjunction. Largest copies changed coordinates first at equal mask size, breaking ties by index. Whole-state transfer is a positive control.

|Patch|Layer 1 transfer|Layer 2 transfer|Layer 1 reachable transfer|Layer 2 reachable transfer|
|---|---:|---:|---:|---:|
|First term|9.5%|0.6%|3.4%|0%|
|Random first size|8.0%|0.1%|2.4%|0%|
|Union|100%|100%|97.6%|93.9%|
|Random union size|87.5%|91.9%|76.1%|52.5%|
|Largest|98.7%|96.7%|95.4%|62.6%|
|Whole|100%|100%|100%|100%|
|Union ablation|47.4%|40.6%|12.5%|8.5%|

Reachable transfer requires both a flip and some input witness. Ablation sets selected units to their low binary state. Single-unit transfers gave 63 and 3 flips in 4,746 attempts per layer, of which only 27 and zero had reachable outcomes.

## 5 · What the intervention establishes

The primary union advantage over matched random patches was **15.0 percentage points** in layer one (95% interval 11.0 to 19.4) and **12.1** in layer two (7.3 to 17.3). These average within parent, then equally across laws, unlike the preceding pair totals. Bootstrap draws condition on parents with discordant pairs and the realized random masks. Secondary comparisons are exploratory.

**Three qualifications matter.**

1. Union masks selected 5.29 and 5.11 of six units on average, including all six on 442 and 367 pairs. Whole-state transfer necessarily reproduces the donor. High transfer alone is weak evidence for localized mechanisms.
2. Any witness may have a different intended label. Requiring the patched state to occur in the original semantic context leaves 691/791 and 451/791 union transfers. The largest-difference control achieved 736 and 456. An apparent advantage on arbitrary reachability disappears with this stronger condition.
3. The reachable reason uses the full input image, including evaluation contexts, after training. This is a privileged diagnostic. Random and difference controls need no such image. The comparison does not establish an information-matched training advantage.

The model has no annotated concept bottleneck. We can verify the states produced by interchange and identify prime conditions under a stated domain. We have not identified a human concept per neuron, proved a causal abstraction or established superiority over concept-based training. Donor decisions can be wrong. Transfer measures control over a prediction, not correction.

**Scientific recommendation.** Preserve the separation between representational loss and downstream misuse. Do not launch E05 or a successor campaign from these results. The early signal was unreliable, and the intervention comparison depends on what counts as valid reachability. Neither result adjudicates prevention during training.

See protocol.md, reproduction.md, metrics.csv, gate.csv, contrasts.csv and patches.csv for scope, replay and raw results.
