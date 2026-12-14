# Can formal explanations improve learning on real images?

**ReasonForge · LR-18 · Internal research report for Professor Adnan Darwiche · 14 December 2026**

We evaluated the direct learning mechanisms from LR-17 on independent official image splits. The question was whether the network's own logical explanations improve learning beyond access to the same labels, validated transformations and training budget.

**None of the eight registered comparisons passed.** On Oxford-IIIT Pet, fresh explanation feedback improved background-shifted accuracy by 0.53 percentage points over its parent. Ordinary verified replay improved it by 0.64. On Waterbirds, overall accuracy rose while worst-group accuracy fell. Changing the formal criteria used to select an update rarely changed the selected update.

| Final residual classifier | Pet natural | Pet shifted | Waterbirds overall | Waterbirds worst |
|---|---:|---:|---:|---:|
| Original | 96.75 | 92.69 | 74.72 | 31.43 |
| Verified replay | 96.82 | 93.33 | 75.21 | 30.48 |
| Probability | 96.84 | 93.25 | 75.19 | 30.46 |
| Direct semantics | 96.77 | 92.98 | 75.02 | 30.71 |
| Fresh explanations | 96.83 | 93.22 | 75.10 | 30.48 |
| Formal selection | 96.81 | 93.25 | 75.25 | 30.57 |

Percent accuracy, mean over 12 paired training seeds. Each row except the parent uses five update rounds. Within an architecture, all seeds share a frozen trunk. The results estimate variation of head training and test sources. They cannot estimate variation across independently pretrained visual representations.

### The most revealing observation

Two Pet images underwent the same change in their finite decision tables after training. On one image the new prediction corrected an error. On the other it introduced an error. Identical changes in logical structure can have opposite semantic value. The label and the validity of the intervention are indispensable evidence.

The final campaign closes with a reproducible negative comparative result. No new algorithmic superiority or universal image guarantee follows.

## Design and evidence boundaries

The original ledger and LR-01–17 remain unchanged. We fixed the protocol in 63b3ffc, image construction in 75b6349, head training in 20605f1 and comparison code in 0dff38e. Commit b10c000 froze the model bundle inventory and primary evaluation before opening the official tests. Historical training splits count as exposed. Archive membership, exact decoded duplicate checks, donor identities and exclusions are documented in datasets.md.

| Official evaluation | Images | Accuracy | Balanced | Macro F1 | ECE |
|---|---:|---:|---:|---:|---:|
| Pet species | 3,669 | 96.75 | 96.03 | 96.26 | 0.65 |
| Waterbirds | 5,794 | 74.72 | 69.42 | 67.08 | 13.76 |
| CIFAR-10 | 10,000 | 83.40 | 83.40 | 83.34 | 4.55 |
| Fashion-MNIST | 10,000 | 85.52 | 85.52 | 85.40 | 4.24 |
| Fashion classes 0 and 1 | 2,000 | 99.10 | 99.10 | 99.10 | 0.32 |

These are original residual classifier percentages. Calibration uses ten equal-width confidence bins. Fashion binary reuses a subset. The high Waterbirds development accuracy of 92.57% did not transfer to balanced backgrounds. The official worst-group accuracy ranged from 29.91% to 32.55% across original heads.

### What was trained

A pretrained ResNet-18 provides 512 features at 128 pixels. A separate randomly initialized three-layer CNN learned 128 features at 48 pixels on each primary task over 24 epochs. After feature caching, every intervention updates the actual linear classification layer. The trunk stays fixed. Each of twelve independent head initializations gets 400 minibatch momentum updates. Each branch gets 20 more accepted updates. We used no retrospective checkpoint selection.

The compact CNN already saw all training labels. We restrict it to matched examples. Active acquisition uses residual features only. These are practical transfer-learning comparisons with modest adaptation budgets. They do not demonstrate what end-to-end retraining could accomplish.

## What a certificate means

For each source and texture define an image generator indexed by a bit mask. On Pet, bit 1 changes annotated background on the left, bit 2 on the right. Boundary and foreground pixels stay fixed at working resolution. A separate diagnostic bit 4 erases the annotated foreground. That operation is excluded from supervised repair. Elsewhere, left and right switches change an added frame. The original image remains inside the frame. A bird's actual scene is never assumed to be segmented.

Let P(k) mean that the argmax after edit k equals the code-zero argmax. A sufficient mask S satisfies P(k) for every k disjoint from S. We return all inclusion-minimal such S. Each minimal flipping edit T supplies a necessary disjunction of unchanged components. The resulting complete reason can be read in both disjunctive and conjunctive forms. Empty support means constancy over these switches.

### Independent checks

The certificate panel contains 55,296 records covering all five tasks, both available architectures, two environments, seed 19001 and selected round and method combinations. We regenerated the interventions separately from the original working images, recomputed CNN features, reran the heads and independently minimized over the subsets. All recorded predictions and supports agreed. This covers FP32 inference under the recorded implementation, with no unrestricted pixel-space claim.

In the eight-code Pet parent panel, 22.07% of source-environment pairs had multiple minimal supports. In 29.30% every support required keeping foreground. In 23.93% at least one nonempty support fixed background switches alone. Another 46.78% had constant decisions. Unchanged boundary pixels and fill geometry can carry information even when foreground is erased.

After fresh feedback, nonempty background-only support rose to 25.68%. This descriptive diagnostic does not establish that actual backgrounds became more causal. In the label-preserving four-code panel, 9.57% changed prediction somewhere. On 4.00% of all pairs the largest one-component change in anchor logit did not itself give a minimal flip. Joint edits can matter. This attribution comparison is limited to embedding changes.

## Two images, one logical transition

![Matched logical transitions on two Oxford-IIIT Pet images](examples.png)

**Read each row left to right.** The columns are the original, left background edited, right background edited and both edited. Labels below each image give the original model's prediction followed by the round-five prediction. These are the first qualifying correction and regression in panel order for the same residual seed and fresh method. Illustrations were selected after scoring.

Both original tables predicted dog on all four inputs. Both updated tables predicted dog on codes 0, 1 and 2 and cat on code 3. For the original dog decision, the empty sufficient support became two alternative supports fixing either background half. The only minimal flipping edit changes both halves.

On panel 16 the true class is cat. Only the double edit is now correct. On panel 102 the true class is dog. Only the double edit is now wrong. Even in the successful row the original prediction remains wrong. A correction on an edited example is weaker than repair of an entire region.

The visual illustrations are separate from the mathematical records. Locate the rows in formal_certificates.jsonl using Pet, resnet, fresh, seed 19001, panels 16 and 102, environments 0 and 1 respectively, and four predictions. Source indices are 3280 and 2160 in the local test manifest. Images remain for private research discussion only.

## Primary comparisons

Positive differences favor the explanation-based method. Effects and paired intervals are percentage points. The last column is the Holm-adjusted two-sided seed sign-flip probability.

| Task and contrast | Effect | 95% interval | W / T / L | Adjusted p |
|---|---:|---:|---:|---:|
| Pet fresh vs semantic | +0.244 | [−0.033, +0.553] | 10 / 2 / 0 | .0156 |
| Pet fresh vs probability | −0.033 | [−0.212, +0.171] | 2 / 5 / 5 | 1 |
| Pet fresh vs replay | −0.106 | [−0.382, +0.179] | 2 / 2 / 8 | .7617 |
| Pet formal vs constrained | +0.073 | [−0.057, +0.260] | 4 / 7 / 1 | .9375 |
| Birds fresh vs semantic | −0.234 | [−0.623, +0.130] | 2 / 2 / 8 | .5469 |
| Birds fresh vs probability | +0.013 | [−0.182, +0.208] | 5 / 3 / 4 | 1 |
| Birds fresh vs replay | 0.000 | [−0.299, +0.273] | 6 / 2 / 4 | 1 |
| Birds formal vs constrained | −0.065 | [−0.273, 0.000] | 0 / 11 / 1 | 1 |

We required at least two points gain, a positive lower confidence endpoint, adjusted p below .05 and no more than one point natural regression. Fresh needed all three comparisons within task. All natural margins held. No effect reached the practical threshold. Failed superiority does not demonstrate equivalence.

### Why the first interval crosses zero

The sign-flip calculation conditions on the particular test images and assumes symmetric paired differences under the null. All ten non-tied Pet comparisons against semantic training favored fresh, producing raw p = .001953. The 2,000 paired bootstrap draws also resample original sources with their variants intact. A few difficult sources affect many heads. For birds we resample within each group and recompute the minimum per seed. Seed consistency therefore coexists with uncertainty over sources.

Development-only paired shifted dispersion suggested at most nine seeds for a rough two-point screen. Twelve were used. That calculation does not establish power for the minimum over groups or generalization to new representations.

## Matched supervision and repeated learning

![Five rounds on the two primary endpoints](curves.png)

The curves show mean fixed-example performance at every round. All arms branch from identical weights and see the same source schedule. Direct constraints penalize inconsistent probabilities. Fresh adds weights from the complete family of anchor supports. Frozen retains the parent structure. Shuffled reallocates the source weights. Contrastive training emphasizes minimal flips. The selector compares five candidate paths including a reason-guided option.

| Fixed information | Pet shifted | Birds worst group |
|---|---:|---:|
| Continuation / random valid augmentation | 92.65 / 92.91 | 31.75 / 30.78 |
| Static / fresh error replay | 93.35 / 93.33 | 30.22 / 30.48 |
| Single / fresh / frozen reasons | 93.22 / 93.22 / 93.25 | 30.46 / 30.48 / 30.33 |
| Shuffled / contrastive | 92.97 / 93.03 | 30.62 / 30.83 |
| Periodic / single session / restart | 92.96 / 92.97 / 92.80 | 30.76 / 30.79 / 31.05 |
| Gradient / maximum / separation | 93.44 / 93.39 / 93.12 | 30.24 / 30.01 / 30.40 |

Fresh Pet scores at rounds 0, 1, 3 and 5 were 92.69, 92.81, 92.92 and 93.22. Birds declined from 31.43 to 31.36, 30.70 and 30.48. Repetition did not reliably accumulate benefits. The session comparator uses the full set of 320 examples at every step. Its label budget and step count match, while processed rows differ.

## Waterbirds and the cost of preservation

The official split contains 2,255 landbirds per background and 642 waterbirds per background. Columns below give percent correct by class and background. Group-supervised controls use privileged training metadata and a full group batch. They do not qualify as autonomous shortcut discovery.

| Policy | Land / land | Land / water | Water / land | Water / water | Overall |
|---|---:|---:|---:|---:|---:|
| Parent | 98.61 | 59.27 | 31.43 | 88.36 | 74.72 |
| Fresh | 98.74 | 60.58 | 30.48 | 87.71 | 75.10 |
| Semantic | 98.75 | 60.24 | 30.71 | 87.85 | 75.02 |
| Group balanced | 96.86 | 61.51 | 45.95 | 90.20 | 76.72 |
| Group DRO | 87.16 | 48.27 | 71.46 | 94.59 | 71.11 |

Group balancing improved both overall and minimum accuracy. Group DRO achieved the highest minimum in this table but switched the limiting group and lost 3.61 overall points relative to the parent. For fresh feedback, sensitivity to synthetic frames decreased from 7.58% to 7.41% even as the worst real group declined. The frame is a poor proxy for the group shift.

![Natural and shifted tradeoffs](frontier.png)

Dashed lines connect nondominated round-five unprivileged policies. Gray points show additional controls. Fresh caused 38 natural-image regression events per bird run across five transitions versus 20.17 for semantic training. Corrected examples subsequently failed 11.42 versus 4.75 times. On Pet, fresh caused 7 regressions versus 3.67. These counts allow repeated events. No general preservation or safety guarantee emerged.

## Where transfer did and did not occur

| Diagnostic endpoint (%) | Parent | Fresh | Direct rules |
|---|---:|---:|---:|
| Compact Pet shifted | 56.29 | 68.49 | 70.19 |
| Compact birds worst | 9.93 | 7.32 | 8.42 |
| CIFAR shifted | 63.96 | 66.15 | 65.45 |
| Fashion shifted | 68.24 | 72.39 | 72.03 |
| Fashion binary shifted | 94.89 | 96.25 | 95.74 |

The compact Pet model offered considerable room for improvement, yet direct consistency gained more. CIFAR and Fashion transformations alter an added frame. Natural fresh accuracy was 83.48% and 85.24% respectively. The reversed parity cue gave 51.82% and 61.46%. These are controlled synthetic shifts on real source images.

### Acquisition and probability

Regime B gives all methods a common pre-rendered pool and 320 additional class labels. On Pet, fresh achieved 93.45%, probability 93.35%, replay 93.59% and direct consistency 92.99%. Birds scored 30.11%, 30.30%, 30.26% and 30.49%. Equal label budgets allow different examples. Segmentation availability is assumed, so we cannot claim an annotation savings advantage.

Bayesian networks with two independent switches at probability 1/4 or 3/4 provide explicit environments. Weighted model counts and probabilistic decision-circuit restrictions agreed on anchor flip risk. The acquisition score uses the worse of the two modeled risks. In the first residual Pet seed, the average per-source worst modeled label error decreased from 7.14% to 6.85%. These probabilities are conditional on the assumed edit distribution. They are unrelated to the frequency of natural backgrounds.

### Unseen background sensitivity

The preregistered Pet shift uses new images but familiar texture generators. To address that limitation separately, we recorded a supplementary procedure after the primary results. Each test source received its own unseen coarse random texture. Parent accuracy was 91.89%, fresh 92.24%, probability 92.27% and replay 92.25%. No primary score changed. Neither texture study validates arbitrary photographic composites.

## What the formal computation bought

Formal selection compares changes in correct supports, defeated wrong supports and constructed correct supports alongside conventional correction, regression and semantic criteria. A menu contains continuation, replay, probability, semantic and fresh updates. The conventional scorer also has the reason-trained proposal. Each selector generates 100 candidate gradient steps and accepts 20.

On the formal trajectory, its choice differed from the regression-penalized scorer on five of 60 Pet menus and one of 60 Waterbirds menus. Differences in later states can produce different menus. The apparent scarcity of useful disagreements limits what can be inferred about a better decision rule.

Across 12 Pet runs, measured head update time totaled 0.067 s for fresh, 0.047 s for replay, 0.450 s for formal selection and 0.454 s for the matched scorer. The corresponding bird totals were 0.067, 0.047, 0.294 and 0.300 s. Feature caching, rendering and independent certification are separate shared costs. Local timings are descriptive. There is no evidence that extra selection cost pays for itself.

### Relationship to LR-01–17

LR-01–04 showed that example choice, optimizer state and preservation controls could explain apparent gains. LR-05–10 established finite internal interventions and representation-dependent limits. LR-11–14 separated refuting many explanations from gaining independent semantic information. LR-15–16 found that family conflicts can select a teacher, while a probabilistic rival often matched it. In the matched follow-up 628 of 640 neural fits exactly copied the teacher. LR-17 removed teaching and found no joint success against shuffled groups and direct rules. LR-18 extends that comparison to real source images.

No independently justified symbolic family maps the observed pixels and training annotations to all relevant species decisions. The image methods therefore do not inherit the MUS, symbolic distillation or hybrid claims. E06 remains inapplicable under the information boundary. No artificial oracle was introduced to complete the table.

## Conclusions for Professor Darwiche

1. **Generalization.** Formal updates transfer operationally to image classifiers. They improved some shifted scores over their parents. A reliable advantage across real tasks was not established.
2. **Matched comparisons.** All eight prespecified comparisons failed. Verified replay and probability remained competitive.
3. **Shortcuts.** Pet dependence on background switches declined modestly. The Waterbirds contrast shows why intervention robustness alone is insufficient evidence of background independence.
4. **Precision of repair.** Both corrections and regressions occurred. A correct logical certificate can accompany an erroneous decision. The data offer no general safety guarantee.
5. **Repeated feedback.** Pet shifted gains accumulated slowly. The bird minimum deteriorated. Frozen and refreshed scores were close.
6. **Cost.** The five-way selector rarely changed the chosen path. Its added computation lacks a demonstrated compensating benefit.
7. **Favorable settings.** Improvements over original models were largest under planted shifts and weak compact features. Direct semantics could match or exceed them.
8. **Unfavorable settings.** When the true nuisance is poorly represented by the available edit family, strong finite guarantees can address the wrong property.
9. **Guarantees.** For each recorded finite table the listed sufficient supports and contrastive edits are exact under the stated FP32 replay. Label validity depends separately on annotation quality and the stated preservation assumptions.
10. **Unsupported claims.** No new formal theory, universal superiority, optimality, equivalence, causal explanation of the visual features, or unrestricted image robustness is established.

**Recommendation.** Close experimental expansion. Discuss the distinction between proving behavior on a chosen domain and choosing a domain that represents the actual failure. The concrete evidence supports a reproducible empirical study of that distinction. It does not support marketing formal feedback as a generally superior optimizer.

The final record includes the complete round tables, paired contrasts, intervention certificates, local checkpoint inventory, supplementary diagnostics and reproduction instructions. No public release or external distribution is authorized.
