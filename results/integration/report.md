# ReasonForge integrated experiments · 12 December 2026

**The filter determined which failures were reachable. The choice among failures still mattered for training.** With source preservation available, three search methods found every attainable failure in our budget. The largest subsequent gain in worst-environment accuracy came from changing the repair loss. In the real-image pilot, giving the sampler explicit background labels improved minority accuracy at a large overall cost.

[Reproduction and campaign limits](../../docs/integration-reproduction.md) · [All runs](runs.csv) · [Paired summaries](summary.csv) · [Witness and layer evidence](evidence.json) · [Independent checks](checks.json) · [Parameter audit](audit.json) · [Checkpoint inventory](hashes.json)

![Discovery counts with and without feasibility, and the Waterbirds group tradeoff](tradeoffs.png)

These are development experiments. Five paired seeds (11, 23, 37, 53, 71) share source splits across methods. Intervals in the summaries use the 2.5th and 97.5th percentiles of paired mean differences over all 3,125 ordered seed resamples. They capture variation across these runs on fixed tasks. Multiple comparisons, small samples and repeated inspection limit inference. We did no multiplicity correction. Only the additional Waterbirds analysis resamples images. No model was selected on official or sealed evaluations. [Historical comparisons](../discovery/report.md) and the [full register](../../docs/experiment_catalog.md) retain earlier protocols and failures.

## Y1 · What information helps find failures?

The five X1 majority parents scored 100% on aligned development examples and 40.96% when both majority codes reversed. The 14 permuted bits encode eight source bits and two correlated triples. We take the first 16 correctly classified aligned repair sources per parent. Every arm shares the same 470 assignments per source within Hamming radius three including the center, or 7,520 logits per parent. One nonidentity proposal per source costs one validation even if invalid. Only validated errors enter training. An independent Boolean rule and replayed quantized classifier check each hit.

The 64 rows per seed use six switches in order F, A, M, S, P, H. F rewards membership in the exact inclusion-minimal local flip family plus 0.1 for intersecting a greedy sufficient reason. A adds one-bit occlusion effects. M maximizes opposing signed margin. S permits only edits preserving the original source. P uses the log mass of a smoothed training-only product Bernoulli model. H counts previously validated successful masks. Scores are min-max scaled and added with common random tie breaks. Four more rows give uncertainty and random predicted-flip controls in both strata. This isolates ranking information given a shared enumeration and free access to the enabled filter. Acquisition costs in deployments with expensive feasibility checks could differ. F bundles two related explanation signals. The older X1 shortest-contrast policy used a different tie rule.

|Ranking|Blind valid / 80|Blind hits|Filtered hits / 80|Shift accuracy blind → filtered|
|---|---:|---:|---:|---:|
|Random|9|1|13|43.01 → 51.62%|
|Uncertainty|7|3|20|42.21 → 45.64%|
|Input probability|1|1|22|43.60 → 47.25%|
|Occlusion|0|0|52|42.72 → 55.42%|
|Opposing margin|0|0|55|42.72 → 56.35%|
|Random predicted flip|5|5|55|46.67 → 54.49%|
|Formal|14|14|55|48.50 → 52.67%|
|All ranking signals|6|5|54|44.36 → 52.92%|

All filtered proposals were valid. **Why the tie?** The numbers of sources with any valid flip were 7, 13, 13, 11 and 11. A predicted flip outranks retention by signed opposing margin under the fixed binary tie policy. Any valid flip contains an inclusion-minimal flip, and any subset of a source-preserving edit preserves the source here. Every minimal flip intersects every sufficient reason, since otherwise the flip would preserve that reason. Thus the filtered formal score also reaches the ceiling. Neither argument guarantees parity for incomplete search or constraints without subset closure.

Averaging each switch over all settings of the other five gives additional hits per 16 proposals of +7.10 for S [5.76, 8.18], +2.66 for F [2.22, 3.17], +0.68 for A, +0.93 for M, −0.21 for P [−0.79, 0.26] and −1.70 for H [−2.09, −1.29]. Reusing a successful edit can waste the next attempt. F adds 1.45 hits blind and 3.88 filtered on average over other signals, yet adds zero to filtered margin alone. Formal plus margin gave 54.56% shifted accuracy.

Filtered margin, random flip and formal averaged 8.4, 9.4 and 10.4 distinct successful masks per seed. Each reached the first hit at mean attempt 1.2 versus 5.0 for filtered random (17 denotes no hit). Greater mask diversity did not imply better repair. Each of 340 branches ran 40 matched AdamW updates with up to 32 of 128 examples drawn from hits, falling back to ordinary continuation for zero hits. Recorded time totals were about 0.04 s for shared scoring, 0.55 s for selection including validation and 6.49 s for fitting, excluding enumeration setup, serialization and full reevaluation.

## Y2 · Which distribution makes a reason reliable?

For each D0 parent we took the first previously certified reason R for class c. The five endpoint distributions are uniform, aligned and reversed with 21-fold weight on three code bits agreeing with truth or its opposite, and two hard restrictions to those respective events. Every parent retained its decision throughout R. Mean semantic reliability P(Y=c | R) was 70.00%, 97.47%, 11.60%, 100% and 0%. Thus conditional error ranged from zero to one despite logical sufficiency. Training frequencies on 353 to 797 matching draws gave 100%, a product estimate averaged 70.93% and the smoothed empirical joint PSDD averaged 84.81%. Exact inference preserves the assumptions of its distribution.

For nonnegative mixture weights summing to one, the conditional is a weighted average of endpoint conditionals with weights proportional to mixture coefficient times P(R). Hence each extreme is attained by a supported endpoint. Zero-mass components contribute nothing and an entirely unsupported event is undefined. The same argument applies separately to classifier retention and truth. Exhaustive increasing-cardinality search required two fixed bits for both probabilities ≥95% under alignment alone and three under the full family on all five parents. All first correct training anchors happened to be assignment zero. These are narrow retrospective truth-oracle certificates.

We ranked eight potentially overlapping candidate reasons per seed by maximum joint mass of reason and error. Winning zero-based indices were 4, 0, 0, 0 and 7. They are not independent risk contributions. Maximum-mass error witnesses were restricted to repair rows satisfying R and checked against all eligible masses. Hard alignment left no supported error. For seed 11 the learned conditional stayed 407/471 as the root probability moved through 0.1, 0.5 and 0.9 because conditioning fixed that branch. For seed 37 it moved from 82.00% to 89.03%. These are local parameter interventions with fixed suffix distributions.

The [circuit contract](../../docs/probability.md) limits compilation to a binary right-linear vtree with up to 16 variables. The audit checks child order, suffix scopes, branch normalization, positive support and all leaf masses. Complementary tests are deterministic, live suffix scopes agree and literal and suffix factors are disjoint. This permits sum-product evidence evaluation and max-product traceback in linear DAG size per pass ignoring rational arithmetic cost. Full compilation and the independent assignment audit are exponential in variable count. The [audit](../../src/reasonforge/integration/audit.py) checked counts, exact evidence masses, supported marginals and MPE against direct sums on 25 domains of one to five variables, covering 1,815 partial observations including 73 impossible events. These checks establish no general PSDD compiler or arbitrary circuit guarantee.

|60-step D0 optimization|Mean minimum development accuracy across endpoints|
|---|---:|
|Continued training|38.63%|
|Uniform repair|72.16%|
|Aligned repair|68.63%|
|Maximum endpoint loss|76.67%|
|Sparse maximum-loss repair|37.45%|
|Fresh initialization with maximum loss|59.68%|

Each repair adds the indicated cross-entropy over complete repair fibers to common training replay. Sparse updates allow only the outgoing weights of unit zero in each hidden layer. The maximum-loss objective gained **4.51 percentage points** [1.76, 7.84] over uniform on worst accuracy, with uniform accuracy 90.86% versus 91.79% and 1.8 versus 0.6 lost anchors. This is a tradeoff under declared environments. The combined environment and layer runs took 2.90 s. The optimization itself has no global optimality certificate.

## Y3 · When can a new head help?

We counted exact dyadic activation tuples over all 4,096 D0 inputs uniformly, using floating logarithms for entropy. At input and first hidden layer H(Y|Z)=0. Four last hidden maps remained injective, H(Z)=12 bits, I(Y,Z)=0.9887 bits and I(A,Z)=1 bit for nuisance bit A at coordinate 8. Seed 53 fell to 9.8734, 0.91894 and 0.79957 bits respectively, with I(A,Z|Y)=0.80590 and I(Y,X|Z)=H(Y|Z)=0.06976 bits. Retaining nuisance information does not establish use by the head.

Out of 2,304 class-zero points, 25, 5, 13, 172 and 20 respectively had a class-one neighbor within Euclidean distance 0.1 in real-scale last hidden coordinates. Seed 53 had a zero-distance pair at 1429 and 4095 alongside the earlier 303 and 1525 witness. Proximity alone supplies no impossibility proof.

For arbitrary deterministic lookup heads with source invariance, connect inputs sharing a representation or a source. A conflicting required label within a connected component proves infeasibility by transitivity. Conversely assigning each component its required label or a default constructs a head. We tested subsets of the eight original source bits in increasing cardinality and independently checked connectivity. Four parents need zero added bits. For seed 53, the balanced 17-label specification needs three (0,2,3), and the full truth table needs four (0,1,2,3). Minimality applies only to this feature library and head class. The full-domain census uses truth retrospectively and cannot estimate generalization.

The [previous affine and staged trials](../discovery/report.md) found all five original affine heads infeasible under the balanced invariant specification. Progressive unfreezing fit the required rows while leaving mean 38.6 inconsistent sources. The lookup result separates affine limitations from actual representation loss. Y2 compares sparse changes, full adaptation and retraining under a common schedule. The earlier AND additions and staged runs use different hypothesis classes or schedules, so we do not pool their rankings.

## Y4 · Probabilistic classifiers and missing features

Each cell gives full accuracy / accuracy with only even input coordinates observed, in percent. Brier scores use full inputs. We used five paired development runs per model per task. Full observations break class ties toward zero. Missing inputs are summed out of the finite joint tables. The neural reference weights completions uniformly and the external engine changes that input prior. The discriminative circuit comes from PR8. Neural features use training-median thresholds and a product readout.

|Model|D0|D4|Brier D0 / D4|
|---|---:|---:|---:|
|Neural|83.16 / 66.96|99.90 / 74.90|.133 / .009|
|Class-conditional independent bits|50.00 / 60.20|69.71 / 50.00|.468 / .268|
|Class-conditional pairs|70.93 / 60.39|73.53 / 50.00|.267 / .200|
|Smoothed joint PSDD|56.86 / 61.47|47.06 / 71.57|.250 / .250|
|Discriminative circuit|77.13 / 59.80|73.63 / 75.49|.153 / .136|
|Neural features|82.75 / 67.35|97.94 / 74.31|.172 / .018|
|Neural plus external prior|83.16 / 60.49|99.90 / 75.49|.133 / .009|

The same 32 repair rows repeated eight times improved independent-bit full accuracy to 52.43% and 73.33%. Refitting with paired structure reached 74.85% and 79.90%. PSDD reweighting left full accuracy unchanged and moved missing accuracy to 62.25% and 74.90%. Add-one counts tie unseen complete assignments. A PSDD can encode the table exactly while sharing too little statistical strength. Full positive support here makes preservation weak compared with the constrained PR9 test. Reconstructing one class as one minus a rounded posterior initially violated positivity. Direct two-column normalization fixed that numerical failure.

Greedy deletion on the first repair example yielded mean neural reason sizes 5.8 and 2.2 versus 4.2 and 4.2 for the joint PSDD. These are model-specific subset-minimal explanations of finite decisions. Ten-bin calibration error for the neural model was .107 and .045 versus .069 and .029 for the near-constant PSDD. Low calibration error alone concealed poor discrimination. Tables include NLL, query costs and sizes. Building all 100 variants took about 1.08 s excluding earlier training. Mean joint PSDD builds took 74 ms on D0 and 25 ms on D4. Exponential completion tables limit scale. Floating fitted scores retain numerical error.

## Y5 · Local language models operating tools

|Policy|Validated failures / 80|Correct diagnoses / 20|Episodes with accepted repair / 5|
|---|---:|---:|---:|
|Fixed|1|3|5|
|Random legal actions|22|7|2|
|Heuristic|55|20|5|
|Single generalist|0|13|5|
|Role prompts|55|18|5|
|Role prompts plus memory|55|14|5|

Thirty episodes used 90 actual training branches. The single, role and memory conditions used the same local Qwen model. All chose opposing margin. Only the role conditions requested feasibility in the original menu. **Reversing the options changed both role conditions to zero hits** in a separate 30-request replay of just the acquisition decisions. All three conditions then chose unfiltered margin. This undermines a teamwork interpretation. Memory also supplied no consistent diagnostic advantage. The heuristic matched or beat every reported score.

Acquisition on hidden X1 and repair on D0 are separate tasks. Diagnosis includes a repeated collision case, affine feasibility, degenerate constraints and paired damage. Three adaptive choices receive tool summaries including logical and probabilistic evidence. The coordinator requires refutation of the old reason, improvement over independent repair, IID accuracy within two points and no new failures under its checks. An accepted branch alone says little about discovery. The model selects legal actions and supplies hypotheses. Only tools compute outcomes. The pilot took about 88.57 s across the original episodes, with 135 local model calls and zero API spend. [Configuration, additional requests and budget](../../docs/integration-reproduction.md).

## Y6 · Three real RGB development pilots

We trained five CNNs per dataset at 32×32 for 100 steps, then compared 40 further matched updates against gray border masking with consistency. Development splits came solely from training pools. Columns report native accuracy and the two final accuracies under all-border masking.

|Dataset|Parent|Continued|Border training|Masked continued / border|
|---|---:|---:|---:|---:|
|Oxford-IIIT Pet|67.05%|67.18%|67.23%|67.10 / 67.10%|
|CIFAR-10|33.28%|35.14%|35.00%|32.26 / 32.37%|
|Waterbirds|85.43%|85.47%|85.59%|85.16 / 85.24%|

The first eight FP32-correct repair images per parent were reused for all three arms. We evaluated all 16 combinations of four three-pixel bands on the quantized networks, 5,760 predictions in total, and replayed minimal contrasts with independent masking code. Waterbirds averaged 33.0 versus 28.2 FP32 development prediction changes under full masking for continuation versus border training, yet worst-group accuracy stayed 5.33% for both. Exact sensitivity in this finite intervention space gives no guarantee that masking preserves semantics or isolates background.

**Post-inspection follow-up.** Pet parent balanced accuracy was 49.96%, consistent with majority collapse. Starting from the original parents, 180 extra steps with horizontal flips and frequency sampling reached 69.15% overall and 56.73% balanced. Equal class sampling gave 61.07% and 61.64%, a balanced gain of 4.91 points [4.06, 5.52].

Waterbirds parent balanced accuracy was 73.43% and worst group 4.00%. Development groups contained 715, 42, 15 and 201 images. Frequency, equal class and privileged equal class-by-background sampling reached 85.69%, 82.47% and 65.94% overall and 10.67%, 15.33% and 57.55% worst group. The privileged gain over frequency was 46.88 points [45.58, 48.18] for the average of seed-wise minima. Taking the minimum **after** averaging predictions' correctness over seeds instead gave +55.04 points [33.33, 64.29] over 5,000 stratified paired image resamples. This different estimand highlights how little the 15-image group tells us. Training group metadata is privileged supervision. No automatic shortcut discovery is implied.

Recorded times were about 33.5 s for initial RGB training, 66.2 s for the debugging trials and 65.8 s for the balancing arms. These short runs expose failures and offer weak baselines. The next discriminating tests are paid-per-query feasibility, randomized menu order with new tasks, and group-blind sampling against the privileged benchmark. All remain open.

