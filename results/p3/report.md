# ReasonForge P3 | What changed after a repair?

**Eliminating the chosen sufficient reason predicted neither independence nor generalization.** In the five Boolean runs, single-reason training refuted every target and reduced independent accuracy by 3.11 percentage points on average. Iterative repair also refuted every target and gained 2.15 points. Every one of these ten networks still depended on nuisance features.

The strongest engineering result came from protecting correct behavior. Adding a training-anchor preservation penalty to multi-reason training reduced the total number of corrupted Boolean assignments from 888 to 86. It also reduced corrections from 1,053 to 554. Which tradeoff matters depends on the objective.

[Measured tables and intervals](tables.md) · [All strategy seeds](strategies.csv) · [Image seeds](images.csv) · [Budget seeds](budget.csv) · [Reproduction](../../docs/p3-reproduction.md)

## 1. Evidence and corrections to the first pilot

The pilot remains frozen. The original totals of 35/54 target refutations and 11/54 development acceptances describe **two different tests**, neither of which required independence. Acceptance could use worst-group improvement alone. Five of those eleven passes came from the same clean shapes parent. A child branch is not an independent replicate.

- [Forensic replay](audit.json) checked the 74 original model hashes against their run records, every finite target, final greedy reason, original witnesses, predicted labels and development metrics. The original ten redundant-cue checkpoints and two successful bounded head updates also replayed. An independent float64 evaluation of the dyadic function matched exact integer logits under a bound on intermediate numerators. The original float32 network is a different classifier.
- A separate subset transform recovered all ten D0 parent families and checked reported R1 minima against them. Three R1 timeouts or exhausted searches in the pilot stay unresolved **for that method**. Complete D0 enumeration supplies independent evidence. No D1 enumeration is called complete.
- The seven historical full-binary Z3 UNKNOWN records were all timeouts. Clean 71 I4 and planted 11 I2/I3/I4 have valid-bar countermodels. Clean 37 I0 and planted 11 I0/I5 have countermodels among unrestricted bit completions. Exact replay fixes every literal, checks the domain, and changes the predicted class. Thus all seven broader claims now have **separate refutations**. The three unrestricted examples have no task-label interpretation. All 34 D1 pilot box queries now have countermodels across the two passes. The finite bar-domain results stand.
- The pilot's generated witness count measures distinct edited rows within a selected batch. Sources can repeat. I2 matched changed-bit counts conditional on I3 success, so this comparison cannot measure equal-budget blind discovery yield. I4 reverses mutable literals starting from a transplant. I5 penalizes true-class log-probability derivatives. I6 adds a logit penalty and extra forward passes. Equal update counts do not imply equal cost.
- The pilot uses immutable state dictionaries, identity preprocessing, class 0 on binary ties and first index on multiclass ties. Quantization rounds weights and biases independently to units of 1/256. Integer inference scales each bias to the layer denominator. The arithmetic and SMT adapters here support the stated input formats and architectures only. Historical query hashes need the accompanying checkpoint, sample, domain and split manifests for interpretation. The SAT evidence is replayable. No portable proof objects were generated.

## 2. Four distinct repair measurements

| Test | Operational definition |
|---|---|
| L1 | Count corrected original edited examples, including partial success. |
| L2 | Exhibit an assignment satisfying the original literals whose new class differs from the old target class. |
| L3 | Exhaustively check every feasible pair differing only in a specified code or in the entire mutable set. Record disagreeing unordered pairs, affected sources and a concrete pair. |
| L4 | Independent development accuracy strictly increases, IID loss ≤2 points and no previously correct-on-all-variants development source becomes fallible. |

These are dimensions, not sequential prerequisites. Correcting even one original semantic witness implies L2 for that reason under identical domain and label conventions. L2 can instead be obtained by changing some other row. A model that always predicts one class trivially passes L3. L4 is an engineering screen on a fixed split. Even a tiny gain qualifies. It does not guarantee strong reversed accuracy or statistical significance.

D0 contains all 4,096 assignments. Its label is (x0 AND x1) OR (x2 AND x3). Split units fix bits 0–7. A is bits 8–10 and B is bit 11. F2 has 150 bars with all 64 border patterns each. A is pixels 2, 31, 57 and B is 5, 16, 61. Both codes were perfectly correlated in F2 training. The worst group metric uses class and alignment of **A only**. Independent evaluation uses uniform nuisance codes. Exact dependence checks cover A, B and both together.

We used seeds 11, 23, 37, 53 and 71 with common parents per task. Main gradient comparisons used 60 AdamW steps, batch 128, 32 replacement rows where applicable. Iteration retained optimizer state across three 20-step rounds. The earlier pilot and F2 study used longer training and different pools. All intervals condition on the split and resample paired seeds, never individual augmented copies. The comparisons are exploratory. No sealed final performance was scored or used to choose a repair. Exhaustive D0 counts describe a known truth function across its entire cube after fitting. They are not estimates on new data.

![Paired strategy changes](effects.png)

## 3. Which Boolean decisions changed?

Across five parents there were 3,167 errors among 20,480 assignment–model combinations. For each comparison we enumerated retained correct, corrupted C, improved I, and retained errors. The change in the number correct equals I minus C. The distribution here is uniform over the truth table, distinct from balanced sampled development.

| Repair | Corrected edits / 36 | L2 / 5 | L3 / 5 | L4 / 5 | C | I | Retained errors | Independent accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single | 24 | 5 | 0 | 0 | 1,937 | 1,380 | 1,787 | 80.14% |
| Eight reasons | 11 | 5 | 0 | 1 | 888 | 1,053 | 2,114 | 83.76% |
| Complete local disjunction | 24 | 5 | 0 | 0 | 2,415 | 1,434 | 1,733 | 77.86% |
| Three rounds | 9 | 5 | 0 | 3 | 360 | 767 | 2,400 | 85.40% |
| Eight plus preservation | 5 | 5 | 0 | 4 | 86 | 554 | 2,613 | 85.11% |
| Uniform nuisance sampling | 6 | 4 | 0 | 5 | 137 | 714 | 2,453 | 85.87% |
| Exact invariant table | 36 | 5 | 5 | 0 | 298 | 2,713 | 454 | 93.08% |

Baseline independent accuracy was 83.25%. The single arm trains on all verified mistakes under the selected conjunction in the repair pool. Multi takes the union under eight R0 reasons from different repair draws. Complete takes all prime implicants for the **same decision**. These sets need not be nested beyond the original conjunction. True-label supervision is restricted to errors. Even so, concentrating on one class can skew updates. Complete-guided training broke 100 of 103 original prime claims across seeds and caused the most corruptions of the three approaches. Multi broke 56/103, iterative 44/103. This is evidence against using the count of invalidated primes alone as a reward. Some original primes can describe legitimate evidence.

**A concrete counterexample to L2 implying L1.** D0 seed 11, multi, sample 54. Its original class-0 reason fixes bits [0,8,9,10,11] to zero. Row 238 satisfies all five and changed from 0 to 1, its true class. None of the eight original edited errors was corrected. At row 54 the new class stayed 0, and greedy extraction added the condition x7=0. A particular sufficient region contracted while a related decision rule survived.

| Seed 11 multi | True | Old → new | Old greedy bit indices | New greedy bit indices |
|---|---:|---|---|---|
| Corrupted row 502 | 0 | 0 → 1 | 0,3,4,9,10 | 1,2,5,6,7,8,11 |
| Improved row 29 | 1 | 0 → 1 | 1,6,7,8,9,10,11 | 0,2,3,4 |

Each literal takes its value from that assignment. For single training, 1,913 of the 1,937 newly wrong outputs had a new greedy reason containing a planted bit. Multi gave 882/888. Preservation gave 86/86. A chosen reason can omit alternative pathways. We therefore also tested paired sensitivity. Across the five D0 multi runs, 33 source–seed combinations newly became sensitive to A and 207 ceased to be sensitive. Preservation gave 1 and 112 respectively. These are changes in functional sensitivity, without a causal claim about internal circuits.

[Partition summaries and hashes](changes.jsonl) cover 227 comparisons including the pilot, bounded heads and intermediate rounds. The [ten additional E3 comparisons](alignment.log) have separate records. Local compressed files retain all four sets and both explanations for every changed assignment.

## 4. Why the redundant shortcut survived

For seed 11 the old reason required five zero bits, [5,16,31,57,61]. It left pixel 2 free. All 300 matching images originally had class 0. After the original I3 repair, 97 matching images violated the claim. That existential result leaves many pairs unconstrained.

- Rows 0 and 3 have the same bar and differ only at pixels 2 and 31 in A. The repaired predictions are 0 and 1.
- Rows 0 and 48 have the same bar and differ only at pixels 16 and 61 in B. The repaired predictions are 0 and 1.

In each case one endpoint lies outside the old conjunction. Breaking the conjunction never imposes equality of these outputs. The [full pair evidence](redundant.json) records both checkpoints, all five seeds and the exact violation rows.

| Original F2 seed | Original support | New violations | A disagreeing pairs before → after | B before → after |
|---|---:|---:|---:|---:|
| 11 | 300 | 97 | 8,661 → 3,245 | 9,721 → 3,321 |
| 23 | 72 | 5 | 9,641 → 8,751 | 10,265 → 9,259 |
| 37 | 204 | 28 | 9,632 → 8,308 | 9,366 → 8,142 |
| 53 | 300 | 96 | 9,621 → 4,061 | 8,991 → 3,787 |
| 71 | 44 | 6 | 10,274 → 8,417 | 9,498 → 7,663 |

In the new 60-step F2 comparison single and multi each achieved L2 on three seeds, L3 on none. Both codes were already active over every source. Source-level migration is therefore difficult to detect here because the measure was saturated. The evidence supports residual dependence. It does not identify a newly learned shortcut or prove a particular hidden-layer mechanism.

**One code at a time.** In [ten additional weight-deletion controls](knockout.json), deleting either code removed all dependence on it, yet the other code still had disagreeing pairs. The original conjunction remained sufficient in every case. A sufficient conjunction may contain newly redundant literals after repair. Testing its sufficiency alone would miss the verified removal of a dependency.

**Two exact global interventions.** Grouping all assignments by permitted source and choosing the majority old decision minimizes changed outputs independently in each group, with ties at 0. A required repair label fixes its whole group. This solves a special finite constrained optimization problem exactly. It uses privileged domain knowledge and all old predictions, without access to held-out truth. Alternatively, zeroing all input weights on nuisance features makes the network independent by construction. Both were exhaustively verified. D0 projection raised independent accuracy to 93.08% but reduced IID from 99.86% to 92.92%. Zeroing yielded 68.61% independent. On F2 projection achieved 56.64% independent and 57.24% IID against 100% parent IID. Zeroing gave 50%. Neither passed L4. In the gradient arms small independent gains can coexist with zero reversed accuracy. F2 is an especially severe failure of the original feature representation.

## 5. Optimization, preservation and ablations

- **Contrastive support and representation.** The nearest opposite output within a repair source differs by an inclusion-minimal set of mutable bits. Consistency on those pairs gave 83.87% D0 independent, versus 82.91% for the general flip-pair arm. Representation learning used normalized embeddings, temperature .2 and opposite-class negatives. Its 84.53% was similar to 84.57% with label supervision on the same pairs. No demonstrated benefit from the extra term.
- **Influence.** A damped inverse Hessian on the binary final margin estimated training-point utility for repair loss. Upweighting the top 32 unique rows gave 82.67%, versus 83.73% for 32 random rows. This local head approximation did not reliably predict full-network retraining effects.
- **Optimization.** Head-only gradients gave 82.98%. The three-round bounded integer head procedure minimized L1 step size for the active labels, adding up to four violations per round. At seeds 11 and 53 the expanded constraints became infeasible within the cap. At 23 and 71 the final solve was UNKNOWN. Seed 37 ended with 16 violations despite solving all three active subproblems. The last feasible iterates averaged 59.39%, with 6,191 corruptions. **No run solved the whole preservation target.** Last feasible outputs are diagnostic candidates. [Constraint traces](cegis.json) and [earlier fixed-anchor comparison](../head.log) give the separate budgets.
- **Exact rule alignment.** Requiring two compatible partial semantic rules corrected errors without changing already correct decisions. A separate synthesis forced exactly the two oracle primes at the all-ones input. Every positive cube was fixed to 1 and every maximal assignment outside their union to 0. Any additional prime would be contradicted by one of those maximal negatives. All remaining rows kept their old decisions, giving minimum drift under these constraints. Complete enumeration confirmed the target family on all five tables. Between 199 and 504 errors remained per table. Matching one complete reason leaves much of the function undetermined.
- **Hybrid.** Multi-witness CE with flip consistency, gradient penalty and teacher preservation gained 1.77 points on D0. Removing preservation gave −0.41. Omitting witness replacement gave +2.38, omitting the gradient penalty +2.05, omitting consistency +2.23. Ordinary task CE remains in every arm. This is a leave-one-out screen, not a full interaction analysis. The training RNG consumes different draws across arms.
- **Controls.** Uniform nuisance resampling gained 2.62 points and worst-case discrete nuisance selection gained 2.31. Both passed L4 on five seeds. They use known editable coordinates. Group DRO on the original observed groups gained 0.12. Perfectly aligned training omits essential countergroups in F2, which reweighting alone cannot create.

## 6. Counterexample quantity and diversity

The D0 union contained 18–29 distinct failures. Caps of 100 and 500 exhausted the same data. We ran a separate F2 sweep using validated wrong endpoints with a correct same-source completion. All requested counts were attained. Concentrated selection exhausts one randomized source at a time. Spread cycles among sources.

![Budget comparison](budget.png)

At 20 failures the spread sample covered 20 sources versus 1.2 on average and scored **1.05 points lower**. At 500 it covered 30 versus 19 and scored 0.31 points lower. The one-example arms were identical. Increasing quantity did not produce a monotonic curve. Selection also changed class balance and code distribution. A follow-up should hold these factors fixed before attributing the difference to diversity itself.

## 7. Model families, domains and real images

D0 independent accuracy on paired draws was 56.03% for linear, 57.46% for a depth-six tree, 71.80% for a 20-tree forest and 83.25% for the pilot MLP. The tree results refer to exhaustive predictions of the fitted scikit-learn functions. The linear and MLP results use dyadic deployment. Five linear reasons extended to the real unit box under rational SMT. **All five MLP real-box queries remain UNKNOWN** after two seconds each plus 65,536 sampled rational completions each. Failure to find a countermodel supplies no proof. [Family and solver records](families.json)

For D2 the only inputs were official training IDX files. Exact duplicate removal preceded a fixed 80/10/10 source partition. We subsampled 2,400 train, 400 repair and 500 development images per seed. Native 28×28 pixels are untouched inside a padded 32×32 canvas. Three binary margin patches redundantly encode class parity, aligned on 95% of planted training draws. Independent controls use uniform triples. The metric below reverses the cue, while preserving the labeled object. Each trained repair used 38 additional optimizer updates. Failure CE trains on reserved-margin flips that changed a correct prediction into an error. This is empirical failure mining with known edit permissions.

| Dataset and model | Parent | Continued | Random edits | Failure CE | Consistency |
|---|---:|---:|---:|---:|---:|
| MNIST MLP | 43.44% | 46.08% | 52.40% | 66.96% | 64.04% |
| MNIST CNN | 53.60% | 56.96% | 63.36% | 78.40% | 78.16% |
| Fashion-MNIST MLP | 51.24% | 53.96% | 57.80% | 65.16% | 60.84% |
| Fashion-MNIST CNN | 61.52% | 62.32% | 64.48% | 70.92% | 70.24% |

All 140 model/preprocessing modes replayed. For planted MLPs we additionally enumerated all eight codes per fixed interior using checked integer arithmetic over native pixel numerators and dyadic weights. The minimum number of fixed code bits guaranteeing the prediction at 000 was zero on 2,575/5,000 parent source–seed cases versus 3,653/5,000 after failure CE. A zero minimum here proves independence across those eight settings **for that interior only**. Across six modes and both datasets, 1,655 of 240,000 assignments differed between float and integer inference. CNN numbers are empirical. No whole-image formal guarantee is claimed.

## 8. Costs, limitations and next experiments

The main comparison recorded about 40.25 summed seconds for candidate work including 24.47 for the five CEGIS arms. D2 optimization consumed about 106.60 summed seconds and the extra F2 sweep 1.49 seconds. These are local CPU wall intervals with separate scopes. They exclude downloads, some discovery, reporting and replay. They are not end-to-end runtime or hardware-normalized costs. No agent or paid model was invoked.

The full [seed tables](tables.md) include negative arms, abstentions where applicable, independent metrics and bootstrap intervals. No comparison establishes a universal winner. Five seeds and one source partition limit inference. Source grouping and exact finite tables are privileged. The image corruption is synthetic. A real image's complete semantic explanation remains out of scope for the present verifier.

1. Repeat the preservation comparison with class-balanced witness and source-matched controls on fresh synthetic worlds. Measure whether fewer corruptions survive stronger controls.
2. Constrain the newly sensitive source count directly, and compare soft head slack against hard feasibility. Report active and global constraint residuals separately.
3. Train environments in which only one redundant code is initially informative. This gives migration analysis room to detect a new dependence.
4. Test whether restricting the zero-code prediction to be stable also helps independent, unedited image accuracy. Keep the official tests sealed for a separately committed campaign.
