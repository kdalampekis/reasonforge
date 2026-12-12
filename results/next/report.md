# ReasonForge | What information actually helps a repair?

**The matched CNN experiment found no additional reversed-accuracy gain from choosing edits by formal sufficiency once ordinary failure training received the same consistency loss.** Verification still answered a different question precisely: which partial patch assignments force a wrong decision. The Boolean study also exposed a trap for an automated investigator. An exactly invariant classifier satisfied every requested anchor by predicting zero everywhere.

[Measured comparisons](tables.md) · [Geometry seeds](geometry.csv) · [Image seeds](images.csv) · [Reproduction](../../docs/next-reproduction.md) · [Roadmap status](../../docs/experiment_catalog.md)

These are exploratory development experiments. All five paired seeds reuse the original parents and source partitions. The official image tests remain unopened. The 4,096-row Boolean census describes the known function after fitting. It never supplies a model-selection score. No paid calls or external jobs ran.

## 1. Reconstructing the earlier findings

We reloaded the saved parents and children, reproduced integer logits using a separate dyadic evaluator, checked function hashes and rebuilt class-conditional partitions. [Replay and countermodels](revisit.json) retain original query identifiers. The new optimizer comparisons later in this report have different minibatch draws and are reported separately.

**Complete reasons concentrate the training labels.** All prime implicants in a decision's complete reason imply the same predicted class c. With two classes every validated semantic error in their union has truth 1−c. Therefore even many different prime implicants can yield completely one-sided supervision. The five earlier pools had class-0/class-1 counts of 0/15, 0/4, 71/0, 20/0 and 32/0. All 2,415 new errors in those runs were on the class opposite the witness labels. All 1,434 corrected rows belonged to the witness class. This is the observed direction of the boundary change, not a theorem about gradient descent.

In the new matched runs complete repair reduced independent accuracy by 5.09 points. Replacing half the 32 repair draws with independently labeled errors from the missing class gave **+1.42 points**. Corruptions fell from 2,379 to 488. The added examples changed both class mix and region coverage. This supports the imbalance explanation without isolating those two mechanisms. It also explains why simply increasing the number of prime claims was a poor measure of supervision diversity.

**The invariant table minimizes a different loss.** For each permitted source z, global independence requires a single class across all nuisance variants. The minimum-change solution chooses the majority old prediction with ties to zero, except where a required label fixes the class. On development sources, no required repair label applied. The uniform majority disagreed with truth in 18 source–seed cases. All 353 previously correct IID draws lost under projection were code-aligned, with only six gains. This accounts for (6−353)/5,000 = −6.94 points. In contrast, independent codes weight configurations much more evenly. A majority over the old outputs can help there even while discarding the correct aligned minority. The regression is specific to this objective and learned parent. The known semantic rule itself is invariant and accurate.

**Preservation changes which moves are inexpensive.** For a reference logit vector t, the penalty is mean squared distance from t on validated, originally correct training examples. At the parent the penalty gradient is zero. Nearby its leading quadratic form is proportional to ΔθᵀJᵀJΔθ, where J is the anchor-logit Jacobian. An update changing many anchor logits becomes expensive even before any label crosses a threshold. In P3, anchor regressions counted over original correct training draws fell from 15 to zero and full-cube corruptions from 888 to 86. The new comparison reproduced the direction, 928 to 79, at a cost in corrections, 1,057 to 538. A penalty does not certify preservation. Each retained rule and decision was rechecked.

**Local repair leaves other paths open.** One violating completion refutes a conjunction. Global independence requires agreement of every feasible pair with identical permitted coordinates. The old seed-11 single and multi models both disagree on Boolean rows 3 and 259, which differ only at bit 8. Both have true class 1. The original seed-11 target fixed bits [0,8,9,10,11] to zero, so these rows are outside it. Fixing every selected error under that target would leave this pair unconstrained.

## 2. Sufficiency, minimality and independence

Let A contain the coordinates removed by a repair. Write z for all others. Assume global decision independence on the actual domain D, so f′(z,a)=h(z) for all feasible pairs. Split the old conjunction into p(z) and q(a). Define

    Zq = { z : p(z) and there exists a with (z,a) in D and q(a) }.

The old claim for class c survives **if and only if** Zq is nonempty and h(z)=c everywhere on Zq. This follows by projecting each matching assignment and, conversely, selecting a feasible completion for each projected point. On a Cartesian domain with feasible q, Zq is the full permitted support of p. In that case p alone is sufficient whenever the original claim survives. Every remaining A literal is then redundant. On restricted domains the same deletion argument requires identical projected supports, or a separate proof that the newly admitted z also map to c. For example, when a=z on binary pairs, protected-only changes are impossible. The literal a=1 can still be minimal for h(z)=z.

We verified the reduced conjunction in all ten single-code knockouts. For F2 seed 11, the original zero-valued indices were [5,16,31,57,61]. With code A removed, [5,16,61] still sufficed and greedy extraction returned [16,61]. With B removed, [31,57] sufficed. The old conjunction remained true but lost minimality. The other code still affected predictions. These are functional facts on the 9,600 feasible bar images.

### Continuous-domain retries

All five prior real-box MLP timeouts received new solver-backed PROVED results. The new encoding propagated exact bounds, simplified 8, 8, 13, 7 and 11 stable ReLUs respectively, and used exact phase disjunctions plus redundant convex upper inequalities elsewhere. The slowest solve took 21.91 s under a 30 s limit. Both encoding and budget changed. The previous [UNKNOWN records](../p3/families.json) stand. The new [proof records](revisit.json) refer to the same dyadic checkpoints and literal values on [0,1]¹². They do not certify arbitrary float32 kernels or real-world semantic validity.

## 3. Repair geometry and shared parameters

We ran 30 methods × five parents with 60 optimizer steps, AdamW at 0.0003, 128 rows per step and 32 replacement rows in supervised repair arms. Draws for the main batch and auxiliary losses use separate seeded streams. The geometry study covers data, objective and parameter changes. Input disconnection and exact finite projection remain separate architectural and symbolic controls. See [protocol](../../docs/decisions/009-geometry.md), [all comparisons](tables.md) and [diagnostic records](diagnosis.json).

| Intervention | Independent Δ pp | Newly wrong | Corrected | Protected rules retained /64 | L2 /5 | L4 /5 |
|---|---:|---:|---:|---:|---:|---:|
| Multiple reasons | +0.33 | 928 | 1,057 | 50 | 5 | 1 |
| Balanced complementary errors | +1.42 | 488 | 886 | 53 | 4 | 3 |
| Temperature-2 distillation | +1.68 | 586 | 956 | 53 | 5 | 2 |
| Logit preservation, λ=0.1 | +2.21 | 395 | 863 | 56 | 5 | 3 |
| Logit preservation, λ=1 | +1.69 | 79 | 538 | 64 | 5 | 5 |
| Logit preservation, λ=10 | +0.78 | 16 | 208 | 63 | 3 | 5 |
| Hard post-update guard | +0.69 | 32 | 196 | 64 | 2 | 3 |
| Conflict projection | +1.66 | 487 | 889 | 54 | 5 | 2 |
| Anchor-Jacobian nullspace | +1.90 | 300 | 735 | 56 | 4 | 3 |
| Combined λp=1, λd=0.1, λw=0 | +2.36 | 175 | 634 | 62 | 5 | 5 |

L2 is refutation of the original sufficient claim. L4 requires strict independent improvement, IID loss ≤2 points and no new failure on an originally robust development source. L1 counts are in the CSV under corrected_pool for the common multi pool. **No gradient candidate achieved full nuisance independence.** All 150 deployments and change partitions were replayed. Each rule was derived from an originally correct training input with a stable source, reduced over permitted coordinates, checked against the four-bit oracle formula and proved sufficient on the parent. Some are contextual rather than prime. A retained originally legitimate rule need not remain minimal.

The hard guard checked every originally correct unique training anchor and every assignment covered by a protected rule after quantization. The accepted fractions of the full update were 1, 1/8, 1/4, 0 and 0. The two zeros are abstentions. On seed 11, the multi update replaced the original reason for sample 54 with [0,7,8,9,10]. Logit preservation at λ=1 returned [0,7,8,9,10,11]. Both had row 238 as a countermodel to the old conjunction. These explanations are equality literals at the sample, extracted in ascending deletion order.

### Layer diagnostics

Cosines compare repair CE with correct-anchor CE at initialization. A negative cosine identifies local first-order tension. It cannot establish which neurons cause semantic errors.

| Seed | Whole | Input layer | Hidden layer | Head |
|---|---:|---:|---:|---:|
| 11 | .23 | .27 | .35 | −.13 |
| 23 | .38 | .32 | .78 | .41 |
| 37 | .52 | .57 | .63 | −.30 |
| 53 | .35 | .63 | .64 | −.40 |
| 71 | −.71 | −.54 | −.95 | −.98 |

The whole-vector sign missed three conflicts in the head. We measured hidden activation variance over nuisance completions of training sources, then zeroed each unit's outgoing connections separately. Of 120 ablations, 109 changed some decision, 59 corrected at least one targeted failure while damaging at least one correct anchor, and none removed global dependence. At seed 23 the highest-variance unit changed 1,474 rows, corrected 15 targeted examples and lost 52 anchors. The lowest-variance unit changed none. This supports shared functional effects of these interventions. It does not identify a unique internal reasoning pathway.

Head-only updates averaged −0.25 pp, the last two layers −0.08, and the first layer alone +1.80. Projecting each proposed Adam step away from positive anchor-loss directional derivatives gave +1.66. Removing the initial 16-anchor margin Jacobian row space gave +1.90. Both are local linear constraints. The rank-1 and rank-2 arms truncate the cumulative weight delta per layer by SVD with fixed biases. They gained 0.48 and 0.64 points. Selecting the top gradient-magnitude decile gained 0.84. Damped final-margin influence upweighting gave −0.41 versus −0.50 for random upweighting, with 772 versus 245 corruptions. Representation consistency and class-filtered contrast gave +0.32 and +0.55. No causal or global guarantee follows from these associations.

### Trade-offs

![Five-objective comparison](front.png)

Dominance uses mean corrected assignments, corrupted assignments, independent accuracy, Euclidean parameter distance and measured fit time. A candidate dominates another when it is no worse on every axis and better on at least one. **29/30** are nondominated with time and **27/30** without. A high-dimensional frontier alone provides little selection pressure. For instance, at ≤100 aggregate corruptions, λ=1 preserved all 64 protected rules and gained 1.69 points. At ≤200, the combined arm gained 2.36 but lost two rules. These are exploratory slices, not new acceptance criteria. Combo names specify preservation, dependency-consistency and squared-weight coefficients respectively; all include a 0.1 masked true-class log-probability gradient penalty. The grid is limited.

## 4. A formally successful but useless head

The integer head loop imposed a validated correction, the first 16 sorted correct training anchors, an L1 change cap of 4,096 numerator units and a growing collection of same-source agreement constraints. Seed 11 proved infeasible within the cap. Seeds 23, 37 and 71 timed out in that loop. Seed 53 passed global enumeration on its first candidate. **It classified all 4,096 rows as zero**, changing 1,775 decisions. The 16 anchors and the correction were all class zero. The guarantee was valid. The specification permitted collapse.

We repeated the experiment with eight anchors per class. The bounded loop established infeasibility at 11, 23 and 53 and left 37 and 71 unresolved. A separate necessary condition required each anchor's entire nuisance group to retain its label. Every such classification is a linear inequality in the final-margin increments. We relaxed the increments to real numbers while retaining the unit positive margin necessary for integral logits.

For seeds 11, 23, 53 and 71 the [rational certificates](dual.json) independently rule out a feasible bounded integer solution. Each stores a small set of rows, A, b and nonnegative rational multipliers y. For Aδ ≤ b and ‖δ‖₁ ≤ 4096, feasibility requires yᵀb ≥ −4096‖Aᵀy‖∞. The saved multipliers violate that inequality under exact fraction arithmetic. [Seed 37 remains UNKNOWN](balanced.json). These results concern one head, a fixed representation, the stated labels and cap. A broader architectural impossibility does not follow.

The [historical head retries](head_retries.json) resolved a different set of bounded subqueries. The old seed-37 cap of 917 was UNSAT. The two P3 intermediate label sets at seeds 23 and 71 were SAT at their queried caps. Of three new timed-out subsets, two yielded replayable candidates with 121 and 144 still-varying sources. The 32-pair seed-23 subset remained UNKNOWN. The stronger global requirement can be infeasible even while a smaller active subset remains unresolved. SAT for one cap is not proof of an optimum.

## 5. Conditional value of a formal image explanation

We reused the same 20 planted image parents. Each selector received exactly the same eligible images, optimizer batches and edit permissions per parent. Among the first 128 repair sources we selected up to 32 with aligned-correct and reversed-wrong decisions under both float and dyadic execution. The four task/model cells contributed 160, 160, 160 and 129 source–seed cases. The 12 methods per parent used 38 steps, 32 sampled replacements except continuation, and one selected code per repair source. Repeated draws are not independent subjects. Unlike the older P3 run these conditions deliberately restrict the pool. Comparisons use new matched controls.

For each fixed native image we enumerated all eight codes using exact dyadic affine and convolution operations, integer pooling numerators and first-class ties. Across 20,480 parent assignments there were 189 disagreements with float execution. The theorem applies to the integer model and those margin variants only. Training and the following development accuracies use the actual PyTorch checkpoints.

**Example.** MNIST CNN seed 11, repair source 12349. The predictions for codes 0–7 were [8,8,8,3,8,3,3,3]. The aligned class-3 source at 111 failed at 000. Fixing the two low bits to zero forces 8 on both 000 and 100. No single bit suffices. Applying those literals produced 100, also a nearest contrast. Ordinary failure training used 000. The class label was inherited because all edits were outside the native image.

| Reversed accuracy % | Ordinary failure | Verified literals | Same-size random | Contrast | Verified + consistency | Failure + consistency |
|---|---:|---:|---:|---:|---:|---:|
| MNIST MLP | 64.28 | 60.36 | 61.20 | 59.92 | 63.08 | 61.40 |
| MNIST CNN | 74.72 | 70.92 | 71.68 | 70.80 | 78.36 | 78.36 |
| Fashion MLP | 63.44 | 60.92 | 61.44 | 59.68 | 59.48 | 55.48 |
| Fashion CNN | 67.44 | 65.28 | 65.96 | 64.92 | 69.52 | 69.88 |

![Paired reverse accuracy relative to failure CE](patch.png)

The verified-only arm trailed failure CE by 2.16–3.92 points and did not beat the same-size random control in any cell. On the CNNs the paired hybrid minus ordinary failure plus consistency was 0.00 pp on MNIST and −0.36 pp on Fashion, with 95% seed intervals [−0.60,+0.72] and [−1.48,+1.04]. On MLPs the corresponding gains of +1.68 and +4.00 were relative to a weak paired baseline. Neither hybrid beat ordinary failure CE. Treat the additional controls as follow-ups on the same development split. The data do not establish equivalence or lack of value on new tasks.

Ordinary reversed failure exploits the exact shift used in the reversed evaluation. Worst-margin dependency search chose that same edit on 601/609 examples. The verified strategy chose it on 312/609. Minimum sufficiency optimizes the number of fixed literals, which need not maximize loss or repair utility. The same-size random and occlusion controls receive the verified size, so they measure the extra value of the *locations*. The shared eligibility screen also uses formal predictions. This comparison does not measure the cost or benefit of blind discovery. [All methods](tables.md) include ordinary continuation, uniform edits, random errors, occlusion, dependency and matched consistency. Independent and IID behavior can diverge from the reversed metric.

## 6. Blind discovery and controls

Each shape comparison used 20 repair draws per seed. Discovery had raw pixels and the model, with no planted mask. Mask overlap was scored afterward. Exact domains enumerate 9,600 valid images. The independent development set holds out bar sources.

| Condition | Independent accuracy | Mean greedy size | Any mask overlap | Equal-size random overlap |
|---|---:|---:|---:|---:|
| XOR planted | 89.64% | 4.79 | 8% | 15% |
| Uniform border | 50.00% | 1.00 | 100% | 33% |
| Redundant codes | 55.99% | 5.96 | 100% | 52% |
| Legitimate marker | 100.00% | 1.00 | 100% | 0% |
| Clean | 89.82% | 4.70 | — | — |

The border and marker both gave one-pixel reasons. Only the border allowed prediction flips with the true label fixed in this comparison. The marker defines truth. Treating its removal as label-preserving would create spurious evidence. The XOR result is a negative discovery result; weak uptake or alternative reasons could both explain it. Absence of overlap cannot certify independence.

On the bundled unplanted handwritten digits, translating one column inside zero padding changed 62.54% of decisions, with mean accuracy falling from 88.32% to 34.01%. This is sensitivity to position in a small MLP. Native-pixel occlusion rankings do not establish a natural shortcut. No CIFAR, Waterbirds or pretrained RGB claim is made. [Probe records](blind.json)

## 7. P4 entry and costs

The trusted offline coordinator exposed [13 typed tools](contracts.json) across seven roles. Its [seed-11 run](operators.log) trained continuation, multi and preservation. The evaluator reloaded candidates and independently rechecked the target and development criterion. Continuation failed. Multi and preservation passed. Multi was selected by independent accuracy, 85.50% versus 84.35%. All three integer functions matched standalone execution. This tests composition, not the scientific advantage of an agent team.

A provider proposes enumerated methods from summary memory. It cannot return a proof or choose a dataset split. Roles are enforced by dispatch in one trusted process, not OS-level isolation. Completed runs verify the summary against SQLite and verify checkpoint hashes on reuse. An interrupted attempt is retained and fails closed. Job, update, round and call caps are hard limits. The wall-time limit is checked at tool boundaries and does not preempt a blocked external provider. No network provider or token spending is enabled.

Summed measured CPU intervals were 3.82 s for geometry fitting, 6.06 s for the first head solver calls, 120.63 s for image training, 18.50 s for the two shared image audits and 22.47 s for blind probes. Costs exclude various setup, trace, solver follow-up and replay work. Consistency arms used extra forward passes. No equal-wall-time claim. [Final checks](final.log) · [Replay](replay.log) · [Experiment ledger](../../docs/experiment_catalog.md)

**Next decisions.** Prioritize balanced, nonconstant feasibility constraints and losses that protect verified contextual rules. Compare preservation choices on new source splits with class and region coverage matched. Test explanation utility on shifts unknown to the selector and disjoint from the scripted reversal. Require a provider-independent budget watchdog and stronger process isolation before connecting any untrusted agent.
