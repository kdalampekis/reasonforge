# Learning from complete reasons

**ReasonForge • LR-01 • Technical discussion draft for Professor Adnan Darwiche**
13 December 2026 · Paired synthetic learning pilot · Internal

**The main result.** The networks learned substantially from corrective examples. Most of that gain was also available without formal explanations. On the three interaction tasks the complete reason improved shifted accuracy over a feature-union control in all eight seed blocks. The mean gain of 0.98 percentage points fell below the registered two-point threshold. Relative to two sufficient reasons it gained 0.016 points. The data do not establish that full enumeration is necessary.

### 1. Motivation

Imagine a model that recognizes wolves in snowy scenes. Changing only the background can reveal an illegitimate dependency. A different test keeps the snow and replaces the animal. If the model still predicts wolf, the same dependency can now hide a change that should matter. Repeating the original prediction as a training label would reinforce that error.

Here the analogue of the animal is a labeled four-bit pattern. A known transformation can change nuisance attributes without changing the source label. A second transformation replaces the pattern with an oppositely labeled training donor. We asked whether the network's own logical reasons tell us which combinations will teach it more than ordinary augmentation.

| Across all four tasks | Shift accuracy | Original-law accuracy | Worst group |
|---|---:|---:|---:|
| Frozen network | 74.29% | 91.04% | 38.48% |
| Continued training | 74.97% | 91.59% | 39.52% |
| Random matched edits | 86.84% | 93.62% | 68.87% |
| Maximum-loss edits | 87.95% | 93.42% | 71.32% |
| First verified error | 88.07% | 93.91% | 72.01% |
| Two sufficient reasons | 88.42% | 94.52% | 71.99% |
| Complete reason | 88.42% | 94.50% | 72.15% |
| Necessary reasons | 88.44% | 94.39% | 72.53% |

Each value averages 32 matched parents, with four tasks in each of eight blocks. The primary comparisons use different prespecified task subsets. These pooled numbers are descriptive. Worst group averages the minimum within each parent over true label crossed with shortcut output.

## 2. Formal foundation and an actual correction

For an observed training decision, fix its three serial bits. Enumerate all 256 assignments to the four core and four nuisance bits. The class formula is true where the network agrees with the decision, including a complemented formula for a negative decision. The weights are trained neural parameters. The certificate covers this finite slice under the specified CPU arithmetic. No surrogate was fitted.

**Sufficient reasons** are matching prime implicants. The complete reason is their disjunction. For a new point with edit set E, it holds iff no subset of E changes the decision. Indeed, the unedited literals allow exactly those subset completions. If they suffice, finite deletion finds a minimal sufficient subset among them. Conversely, retaining any sufficient term rules out every flipping completion.

This gives the dual representation. Every minimal flip is the support of a prime clause of the complete reason, a necessary reason. A point satisfies the reason formula exactly when its edit set contains no such support. A larger edit can violate the formula and restore the original prediction. The Boolean clauses and disjunction encode the same information. Choosing how to use them is a separate intervention.

**Worked example from seed 4701, task 1, training row 57.** Input 1177 has label and prediction 0. Bits 0–3 are core and 4–7 nuisance. A mask denotes the bits fixed to their anchor values. The parent has four sufficient masks, 22, 38, 70 and 116, and five necessary masks, 4, 18, 34, 66 and 112.

Donor 59 supplies label 1. The complete policy changes mask 130, producing 1051. This keeps term 116 intact, so the parent must still predict 0. Independent validation gives 1. The union policy instead changes mask 34 and gets 1211, which the parent already classifies correctly. After training on the complete policy's whole batch, the original anchor has just one sufficient mask, 6. It fixes core bits 1 and 2 to zero and rules out either true conjunction, independent of nuisance. This example illustrates a mechanism. The effect of one row was never isolated.

The proof follows Shih, Choi and Darwiche (2018, Def 5), Darwiche and Hirth (2023, Defs 1–2, Thm 2), Darwiche and Marquis (2021, Thm 10) and Darwiche and Ji (2022, Props 9–11). [Formal audit and non-binary checks](review.md).

## 3. How explanations entered training

**Semantic contract.** The true label is (c0 AND c1) OR (c2 AND c3). Only training examples, labels and the distinction between core and freely variable nuisance coordinates enter corrective selection. Every method can use the same labels and transformations. A separate implementation checks every generated label. The protocol assumes perfect nuisance annotations. It does not establish performance with noisy or unknown annotations.

**Shortcut environments.** Each training row has four nuisance bits. Their shortcut output agrees with truth with probability 0.94 before sampling. The four rules are a single bit, either of two conjunctive pairs, both of two disjunctive pairs and a switch between AND and OR depending on c0. At evaluation all 16 nuisance patterns are equally weighted for each withheld identity. The original-law score reweights those same predictions analytically.

**Paired design.** Each block assigns four serial tags to training, two unused to development and two to evaluation. All 16 core values occur per tag. A source is the pair of tag and core. The 64 original rows supply 128 corrective slots, half preserving the core and half substituting an opposite-label donor with the same tag. Every augmented batch has 64 positives and 64 negatives. Alternative edits of the same size share a seeded order. Repeated examples are retained. Every continued model starts at the frozen 11–32–16–1 ReLU parent and receives 50 full-batch Adam steps. Parent fitting took 120 steps. All parents fit their original training points.

**From logic to input.** On same-label slots seek an exit from the anchor region. On changed-label slots keep the region to expose incorrect invariance. One and two take the first one or two masks in integer order. Complete uses all terms. Union demands that all mentioned coordinates remain unchanged, a restrictive control. Necessary prioritizes an exact minimal reversal, then supersets, or avoids clause violations where retention is wanted. Ties and infeasible preferences take the first available maximum. No extra labels are purchased by a fallback.

**Comparators.** Random, gradient sum, first- and second-order finite differences, first true error and maximum BCE share menus. Single gradient edits and complementing all nuisance bits differ in size. Continued ERM, gradient regularization and frozen-error upweighting receive no new examples. The last collapses to continued ERM because parents have no training errors. This pilot uses augmentation as the treatment. It does not evaluate a new logical loss.

## 4. Four registered predictive comparisons

| Study and task set | Policy minus control | Gain in pp | 95% interval | Wins | Holm sign p |
|---|---|---:|---:|---:|---:|
| E01 simple | One − random | +1.538 | [0.391, 2.881] | 7/8 | .211 |
| E02 all | Necessary − verified | +0.372 | [0.092, 0.671] | 7/8 | .211 |
| E03 interactions | Complete − union | +0.977 | [0.716, 1.294] | 8/8 | .031 |
| E04 interactions | Complete − mixed | +0.798 | [−0.114, 1.709] | 6/8 | .289 |

![Paired block differences and marginal percentile intervals](tables/effects.png)

**No primary effect cleared two points.** E03 has a consistent direction under the registered sensitivity test. Its interval lies entirely below the practical threshold. E04 is directionally uncertain. E01 leaves room for a larger effect. These small pilots cannot prove equivalence or absence of an effect.

Each block contributes one difference after averaging the prescribed tasks. Intervals use 20,000 common block bootstrap draws with seed 4720. Sign tests count positive versus negative blocks with two-sided exact binomial tails and Holm adjustment over four endpoints. Intervals are marginal and use magnitudes, while sign tests ignore magnitudes. These quantities describe variation under the seeded procedure conditional on the fixed task designs. Blocks reuse the same finite universe, with some repeated evaluation tags. The evaluation is disjoint inside each run. It supplies no independent population replication.

All learned variants were fit before evaluation. No hyperparameter search, parent rejection, withheld-example augmentation or exposure to previous protected tests occurred. [Raw results](tables/raw.csv) · [All contrasts](tables/comparisons.csv) · [Primary results](tables/primary.csv).

## 5. What the networks learned and what remains unresolved

**Grouping versus quantity.** On the three interaction tasks, complete reached 90.470%, compared with 89.494% for union, 89.819% for one, 90.454% for two and 90.397% for maximum loss. Complete minus two was +0.016 pp [−0.260, 0.358], split four wins and four losses. The contrast against maximum loss was +0.073 [−0.448, 0.585]. The union control discards grouping and changes region size. Its loss cannot identify a pure effect of logical syntax.

**How often was the information used?** Across 4,096 possible slots per policy, complete changed 711 choices relative to union, 326 relative to two and 38 relative to necessary. There were 2,700 slots with at least three sufficient reasons. Even there only 326 choices differed from two. With 2,515 complete-policy slots having no preferred option, the tie rule often determined training. Of 2,937 exits, 538 left the prediction unchanged. Of 2,048 changed-target slots, 346 retained a sufficient region and therefore exposed a certified parent error. These are post-run mechanism diagnostics, not new tests.

**Hardness and preservation.** Complete found actual errors on 39.97% of its slots compared with 22.97% for random and 58.25% for verified mining. The larger error share did not reliably yield better transfer. On held-out inputs complete corrected 15.28% of all cases and regressed on 1.15%. Its share of wrong predictions above 90% confidence fell from 19.29% to 4.75%. A gradient penalty alone improved shifted accuracy but lost 3.93 points under the original distribution.

**Dependence.** The fraction of evaluation identities with any nuisance-dependent prediction fell from 67.68% to 31.93% with complete. New sensitivity appeared on 0.39% of identities. Among true-label-changing one-bit core edits, unchanged predictions fell from 59.22% to 29.08%. Training anchors with a nuisance-free sufficient reason increased from 25.63% to 70.56%. Only 0.24% of parent anchors had both a pure core and a pure nuisance term. The setup provides little evidence about selectively removing competing pure shortcuts. A nuisance-free term can still encode the wrong concept.

## 6. Literature, scope and recommendation

The full prime family is a representation of the complete reason. It cannot add information to itself. Completeness earns its cost for learning only if the extra terms change usable supervision in a way that matters on new inputs. Here the two-term and full policies produced similar learning even with frequent multiple reasons.

Related work already converts feedback into corrections. Teso and Kersting's CAIPI varies flagged irrelevant features. Dreossi et al. augment with verified errors. Sivaraman et al. use monotonicity counterexamples. Ross et al. constrain gradients. Bassan et al. jointly learn sufficient masks. Stammer et al. use an explanation critic, and Chen et al. use attribution-selected counterfactual augmentation. These methods differ in the meaning of a reason, external supervision and objective. Our gradient and interaction baselines are adaptations. We did not reproduce every published alternative. The [comparison matrix](matrix.tsv) and [search notes](review.md) do not establish priority.

**What is supported.** For these synthetic MLPs, donor labels and nuisance permissions enabled substantial transfer to other serial tags. The particular complete policy improved on this union rule by a small amount. Most improvement over ERM was also achieved by random valid edits. All augmentation arms changed the class balance relative to ERM. This cannot explain their paired differences in label counts, which were matched, but could contribute to improvement over ERM.

**What is open.** Generalization to new core combinations, independent naturalistic tasks and incomplete semantic guidance remains unresolved. The same core and nuisance combinations can recur under new tags. One architecture, a small core, a fixed integer ordering of terms, a limited intervention menu and large overlap in selected examples limit identification. No intervention establishes that certification itself causes a gain. No selective preservation guarantee, causal interpretation or theorem of improved learning follows.

**Recommendation.** Retain this as an exploratory methods result. Do not submit a superiority claim or advance to real-world validation. The most useful unresolved question is whether additional terms change corrective supervision when two reasons and the complete reason have genuinely different feasible interventions. Any follow-up should fix those conditions from training data alone and preserve an unconditional comparison. No confirmatory sample size follows from these eight blocks without a new independent sampling model.

[Protocol](protocol.md) · [Dashboard](dashboard.md) · [Reproduction](reproduction.md). The historical 046 finding concerns nomination and cannot settle this learning question.
