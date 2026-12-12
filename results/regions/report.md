# Does keeping an entire sufficient reason improve repair?

**Development study, 11 December 2026.** Five paired model seeds (11, 23, 37, 53, 71) on fixed source partitions. [Interactive Pareto view](frontier.html) · [Run table](runs.csv) · [Paired estimates](summary.csv) · [Reproduction](../../docs/regions-reproduction.md) · [Progress](../../docs/progress.md)

The strongest formal result concerns **feasibility**. Every balanced invariant affine-head problem, including the previously unresolved fifth case, is impossible with the given quantized features. Changing the representation yields constructive solutions. The strongest negative learning result concerns **region coverage**. Giving every certified code positive training weight did little for generalization or whole-region correction. A small-budget advantage over point training also appeared with random masks.

Intervals below are percentile intervals over all 3,125 ordered paired bootstrap resamples of five seeds. They quantify variation over training seeds conditional on the split. These small exploratory comparisons share images, do not correct for multiple comparisons and cannot establish equivalence. All accuracies are development measurements. Full Boolean and shape censuses are descriptive function audits. No final outcome was used to fit models.

## 1. Keeping the region

For each original CNN take the same first eligible sources from the earlier 128-source repair audit, capped at 32. The aligned input is correct and the reversed input wrong in both deployment conventions. There were 160 MNIST and 129 Fashion-MNIST seed-source pairs. Fix a source and its interior. Let f be the reversed code and M a minimum-cardinality fixed mask for its dyadic predicted class. The verified region consists of every k with ((k XOR f) AND M) = 0. Enumerate all eight codes and check every smaller mask. This proves sufficiency on the specified three-bit code domain only. Padding edits leave the source interior identical. The label is inherited from the original training image.

All arms evaluate the same eight codes on each draw. Within each of 38 AdamW steps replace 32 examples with source draws. Average cross-entropy over the effective batch and add mean squared logit discrepancy to the aligned endpoint, normalized over the selected codes per source. Include every verified code equally (mean), cycle through them (cycle), or select the current maximum CE within the region (worst). The latter is exact discrete maximization at each update. Information selection uses the smallest absolute parent true-class margin in the region. Contrast uses a nearest wrong code to the aligned input. Mixed adds 0.1 times the mean squared mixed second difference across cube faces. Random and occlusion regions share the exact mask cardinality and reversed endpoint. Uniform resamples an arbitrary code. Oracle averages over all eight known mutable codes. These are privileged fixed-margin comparisons, with shared eligibility and alignment information.

|Method|MNIST reversal %|Fashion reversal %|MNIST all-code correct %|Fashion all-code correct %|
|---|---:|---:|---:|---:|
|Ordinary failure|78.36|69.88|77.36|64.96|
|Verified point|78.36|69.52|77.24|65.32|
|Verified region mean|78.28|69.80|77.32|64.92|
|Cycle|78.08|69.52|77.28|64.72|
|Worst|78.24|69.64|77.28|64.80|
|Mixed interaction|78.32|69.76|77.36|64.88|
|Contrast|78.24|69.96|77.20|65.88|
|Small margin|78.36|69.72|77.24|65.44|
|Random region|78.24|69.76|77.36|65.00|
|Occlusion region|78.24|69.48|77.36|64.64|
|Uniform code|77.76|70.28|76.96|66.24|
|Oracle full cube|78.04|70.32|77.28|65.88|

**Primary contrast** of region mean minus ordinary failure on reversal was −0.08 pp [−0.56, +0.20] for MNIST and −0.08 [−0.84, +0.72] for Fashion. Drift across development codes fell from 14.56% to 14.50% and 15.87% to 15.27%. Relative to matched random regions the gains were +0.04 [−0.12, +0.24] and +0.04 [−0.44, +0.64].

**Coverage and verification.** Region mean raised the fraction of certified code assignments receiving training weight from 63.54% and 49.79% to 100%. Independently reloading and rounding the CNNs, replaying the parent numerator tensors and checking every region code gave the following counts of fully corrected regions. These are the original repair sources. They provide a direct check of optimization and cannot estimate transfer. Float32 development results above are separate.

|Dyadic whole-region corrections|Failure|Mean|Worst|Failure at eight|Mean at eight|
|---|---:|---:|---:|---:|---:|
|MNIST|133/160|133/160|133/160|38/40|37/40|
|Fashion|85/129|84/129|83/129|30/40|31/40|

**Eight-source experiment.** The first two arms below were paired in advance. The last four were added after seeing the first comparison, with no new split. Eight refers to unique repair sources per model. The original eligibility search and the update budget are unchanged.

|Reversal %|Failure|Mean|Random region|Occlusion region|Oracle full cube|Uniform code|
|---|---:|---:|---:|---:|---:|---:|
|MNIST|76.24|76.60|76.72|76.68|76.28|75.92|
|Fashion|67.96|68.92|69.28|68.80|69.52|69.84|

Mean minus failure was +0.36 pp [+0.16, +0.60] and +0.96 [+0.56, +1.32]. Mean minus random region was −0.12 [−0.20, −0.04] and −0.36 [−0.68, −0.12]. Random regions still borrow the size of the verified mask. These results give little support to an advantage from the particular verified literals. More diverse edits, shared eligibility or mask sizes remain possible explanations. Testing a size distribution estimated on separate sources would help isolate that information.

## 2. Parameter interactions and decision changes

The original and new runs share the five D0 parents. At initialization compare loss gradients on the multi-error pool and correct training anchors. Opposed signs among coordinates with nonzero gradients on both sets occurred in 334/874, 193/474 and 38/60 weights from first layer to head. Bias counts were 27/79, 7/30 and 6/10. These counts do not identify causal circuits.

[All ablations](ablation.json) reproduce 59/120 single-unit interventions that improve at least one selected error and harm at least one correct anchor. Zeroing one outgoing column per hidden layer produced both effects in 410/640 pairs. In 249 pairs at least one input changed only under joint ablation. In 89 pairs at least one selected failure was fixed only jointly. Threshold crossing alone can produce that pattern.

Each learned intervention uses 60 AdamW updates, 32 replacements per 128 and a unit teacher-logit penalty on correct anchors. The null projection removes the initial Jacobian row space of both logits on 16 balanced anchors. Projection removes adverse first-order components against the current anchor CE gradient. Rank two truncates weight changes with frozen biases. Targeted retains the top gradient decile. Staging opens the head, last two layers, then all layers for 20 steps each. Hard checks the dyadic result against all training anchors and certified contextual regions, backing off if needed. Relation penalizes within-source logit variance. Contrast pairs hidden representations. The counterexample objective adds current maximum CE over a source's 16 variants and minimum CE over the original witness pool, surrogates for universal correctness and existential refutation. Hybrid adds contextual teacher loss and hard checks. These soft objectives do not certify satisfaction.

|Method|Independent accuracy %|Gain over parent pp|Improved rows|Corrupted rows|
|---|---:|---:|---:|---:|
|Teacher|84.94|1.69|538|79|
|Hard|84.94|1.69|538|79|
|Staged|83.97|0.72|266|63|
|Targeted|83.59|0.34|250|101|
|Rank two|84.87|1.62|516|72|
|Projection|85.06|1.81|529|69|
|Null|84.28|1.03|339|60|
|Contrast|85.15|1.90|555|60|
|Relation|85.23|1.98|571|75|
|Counterexample objective|85.52|2.27|664|135|
|Hybrid|85.49|2.24|606|104|

Counts sum over 20,480 assignments. Relative to teacher, hybrid gained +0.55 pp [+0.37, +0.75] but corrupted 25 more rows. Contrast gained +0.21 [+0.01, +0.49] and corrupted 19 fewer. The hybrid retained all 64 contextual rules, yet 104–154 of 256 sources per seed still varied across nuisance settings. No learned variant met global invariance. The earlier [geometry grid](../next/report.md) includes the original alternatives without teacher and a hybrid at +2.36 pp over parent. This extension does not establish a new best repair.

The run table marks each per-seed Pareto frontier maximizing independent accuracy for D0 or reversal accuracy for digits while minimizing decision drift. D0 construction and optimization are separate comparisons. Hybrid was on four of five learned frontiers, staged on four and counterexample optimization on three. Each changed Boolean assignment has its old and new inclusion-minimal masks in the local NPZ files. For seed 11 the target mask changed from 3841 (bits 0,8,9,10,11) to 3905 (adds 6) under hybrid. The original reason was refuted, yet the replacement still mentioned the shortcut.

## 3. Specification and representational feasibility

The older zero classifier satisfied a weak invariant specification. Here each balanced specification requires eight correct anchors per class, one correction and a single decision across all 16 variants of every source. Adding a forbidden-reason check means the original reason must cease implying its old label. The stricter audit also requires preserving all contextual rules and correct training anchors plus at least 90% training accuracy. That utility threshold is an exploratory diagnostic. Training utility alone does not protect rare inputs.

**Proof.** Each required source fixes the label of its whole fiber by invariance. For opposite classes, equal convex combinations of hidden coordinates force equal affine margins. Class 0 requires a nonpositive margin and class 1 requires a strictly positive margin under first-index tie breaking. Equal barycenters contradict these inequalities. This argument allows arbitrary real affine coefficients, both head rows and any modification budget. The feature map is fixed at its quantized values.

Earlier multipliers for seeds 11, 23, 53 and 71 have zero residual and yield those barycenters directly. Seed 37 required case reasoning. Assuming the excluded class for each free source in sequence produced a rational hull intersection. The forced assignments were 0→0, 2→0, 3→1, 4→0, 5→1 and 6→1. A final intersection contradicts the enlarged required set. [Proof records](hull.json) contain all supports and fractions. The independent checker reconstructs the integer hidden coordinates from checkpoint tensors, recomputes the specified anchor labels and checks each implication without a solver. The earlier UNKNOWNs remain in the history. This proof resolves this specific balanced head problem only.

|Change|Balanced passes|Stricter passes|Integer L1 range|
|---|---:|---:|---:|
|Disconnect four mutable columns|0/5|0/5|3,033–3,627|
|Disconnect and refit affine margin|5/5|0/5|4,453–781,950|
|Rewrite two units per hidden layer using formula|5/5|5/5|4,586–8,368|
|Widen both layers by two using formula|5/5|5/5|1,640–3,201|

Distances count changes in units of 1/256 across the whole network with new coordinates padded by zero. The LP minimizes absolute separator coefficients using a unit margin, then rounds and exhaustively replays. Its distance is a witness cost, not a minimum change. Refit lost 104 correct anchors and 1,171 correct rows across seeds. At cap 4,096 only widening among these constructions succeeded for all seeds. The two formula interventions deliberately inject the true conjunctions and cancel the old margin. They demonstrate representability under dyadic arithmetic. Their tiny positive margins make them poor candidates for unverified float deployment. They are privileged bounds on feasibility. The escalation tool recommends reviewing implicated constraints or changing features when the unbounded obstruction replays. A failed construction alone leaves feasibility unresolved.

## 4. Additional domains

A new spatial CNN with one eight-channel convolution and a linear readout trained on 2,048 shape draws. The paired arm adds consistency over random variants for 32 updates. On planted shapes mean development accuracy rose from 80.40% under continuation to 84.42% (+4.02 pp [3.14, 4.67]). All-code correctness rose from 21.33% to 42.67%. On independent shapes accuracy changed by −0.12 [−0.50, +0.15]. Exact decision-changing edges fell from 232 to 74 there. The legitimate marker control reached 100% and retained all 24,000 marker edges across parents. Removing those dependencies would be incorrect.

Synthetic admissions has eight permissible bits, a protected bit and its noisy proxy, with all four protected/proxy pairs feasible. The first three permissible bits alone decide the majority label. The 10→32→16→2 network nearly saturated the task. Continuation achieved 100% development accuracy. Consistency reached 98.63% (−1.37 pp [−3.92, 0.00]). Across seeds, direct protected and proxy flip counts went from 4 and 2 under continuation to 58 and 32 under consistency. A relational penalty can worsen exact dependence. The finite intervention definition permits changing either bit alone. Group accuracy and edge witnesses are reported separately. No real population fairness claim follows.

On independently coded CNN parents, horizontal translations of unmarked interiors by up to two pixels changed 326/640 MNIST and 262/640 Fashion repair predictions. [Screen counts](screens.csv) include 255 and 173 originally correct predictions that changed. IDs can repeat across seeds. Padding prevents content loss. These empirical sensitivity cases lack independent semantic adjudication, so no natural shortcut or causal claim is made.

The local RGB contract and baseline runner are implemented. No local training manifests were available for pets, CIFAR-10 or Waterbirds. Their real experiments remain unexecuted. No test downloads, cloud runs or paid model calls were made.

## 5. Decision benchmark

[Recorded actions and scores](benchmark.json) cover ten tasks repeated over the five seeds. AG1–AG8 are tool-grounded exercises with limited menus. AG9 retrains the chosen component recipe and replays the full decision vector. AG10 runs the role-scoped coordinator with three jobs of 60 updates, 32 calls maximum, 120 seconds and zero API budget. Only the evaluator scores outcomes. See [rubrics](../../docs/decisions/014-transfer.md). AG4 deliberately exhausts the solver budget and requires abstention. AG7 reuses the same verified constant case. AG5 checks the measured regression symptom. The mock team uses role-tagged deterministic rules in one process. The memory variant sees earlier seed summaries. Each policy has its own campaign ledger.

|Mock policy|AG1|AG2|AG3|AG4|AG5|AG6|AG7|AG8|AG9|AG10|Total|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Fixed|1|3|4|5|0|0|0|5|5|1|24/50|
|Generalist|1|3|5|5|5|5|5|4|5|2|38/50|
|Specialist rules|5|5|5|5|5|5|5|5|5|5|50/50|
|Specialists with memory|5|5|5|5|5|5|5|5|5|4|49/50|

These are **infrastructure tests**. The specialist heuristics encode several scoring rules directly. Candidate menus, deterministic choices and historical access account for differences. AG10 memory also changes the proposed methods. There is no isolated estimate of collaboration or memory value. Agent-designed code, open-ended scientific design and real language model evaluations remain open.

## 6. Costs and limits

Recorded CPU elapsed times include 336.77 s of training for the first 140 CNN candidates, 97.15 s for 40 post-inspection controls, 12.18 s for integer rechecks and sensitivity screening, 2.21 s for D0 fitting and constructions, 16.43 s for transfer trials and 5.32 s inside mock policy loops. Timing scopes differ and exclude some preparation and audits. Equal forward budgets on images deliberately spend computation on codes with zero loss weight. Source counts and result hashes appear in the run records. The principal remaining questions are transfer across splits, independently supported natural defects, stronger exact partial-layer search, size-only controls independent of formal extraction and harder held-out agent tasks.
