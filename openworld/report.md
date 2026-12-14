# When every surviving hypothesis is wrong

**ReasonForge · LR-15 · 14 December 2026**

Can neural explanations reveal that a learner needs a larger hypothesis space? In 80 out-of-family draws, a hybrid acquisition policy rejected the starting grammar 62 times, versus 50 for entropy within that grammar. The paired gain was **15 percentage points** (95% interval 6.25 to 23.75). The registered comparison passed. Its advantage was concentrated in one target type.

![Rejection by query budget](rejection.png)

**Two controls did better.** A committee admitting one extra training error found 73 failures. Predictive entropy with an explicit larger grammar and an unknown component found 77. The latter received more structural prior information. Neither needed neural explanations.

**Expansion is a separate problem.** On the hybrid transcripts, ranking expansion candidates by neural prediction distance found a consistent candidate within 32 checks in 48 of 62 cases. Prioritizing edits of prime conditions found 47. Once the network fit the observations, the edits often had no trigger even though the original symbolic family was inconsistent.

**Disposition.** Preserve the positive comparison with closed entropy and the negative comparisons with stronger controls. This is a bounded synthetic study. It does not establish an explanation-specific advantage in open-world learning.

## 1 · What were the 34 additional LR-12 refutations?

We reconstructed the original 48-point acquisition pool for each of 40 parents. An initial failure witness is a queried input misclassified by the original parent. Earlier numbers of current mistakes used changing predictions. Each point is counted once per parent. A component links initial errors by one-bit steps at fixed target class within the pool. A signature records the set of initial primes containing a point. These are two operational definitions of diversity.

|Measure|Entropy|Combined|
|---|---:|---:|
|Original primes refuted|153|187|
|Refutations exclusive to this policy|35|69|
|Unique initial failure witnesses|125|127|
|Distinct signed components hit|83|84|
|Distinct prime signatures hit|116|120|
|Initial errors under refuted cubes, union|331|364|
|These union errors corrected after updates|260|311|
|Newly wrong pool inputs|79|63|
|Remaining errors in entire pool|225|180|

The two policies shared 118 refuted primes and 62 witnesses. The 34 net additional refutations did not correspond to 34 additional unique witnesses. The paired mean difference in witnesses was 0.05 per parent (95% interval −0.30 to +0.40). The original-error union covered 17.24% versus 18.96% of uniform pool mass. Overlapping regions were deduplicated within each parent.

Every directly queried initial mistake was corrected. Exactly zero directly refuted primes survived unchanged as primes. Yet 56 versus 57 refuted regions still contained at least one original mistake. Among all initial defective primes, 30 versus 23 persisted verbatim. Re-extraction found 150 versus 126 defective final primes including new ones. Observed repair under different transcripts is descriptive, with different opportunities for correction. These pool outcomes do not replace reserved-input evaluation.

**Provenance correction.** LR-11 training-time relations came from restricted labels. Its negative result cannot directly evaluate feedback from the evolving classifier. LR-12 and this study query actual classifier behavior.

## 2 · Detecting a missing hypothesis

Five strata each have 20 parent draws. A parent is a target, a random split and a network initialization. There are 76 distinct truth tables, including 57 outside the initial family. Six Boolean bits define 64 inputs. Initially the sixth channel is fixed to its low value. Six randomly chosen labels start each trajectory. Ten further queries come from a 48-point acquisition pool. Sixteen reserved targets never enter selection, expansion or training.

H₀ contains exactly 100 distinct monotone disjunctions of one or two terms, each using one or two of five visible variables. The four departures are three incomparable width-two terms, XOR with an alternative literal, a width-three term with an alternative literal, and a term requiring the hidden sixth bit. A label is acquired only after the query has been selected. A learner sees neither the true formula nor its stratum.

**Certificate.** Eliminate every hypothesis disagreeing with an acquired label. Empty survivors prove inconsistency with H₀ under exact observations. For each policy the audit independently computed every hypothesis's first mismatch. The last such elimination gives the first time of rejection. Failure to reject within budget leaves the case unresolved. Fourteen out-of-family parents were already inconsistent at initialization, including eleven XOR cases.

**The three-bit example.** Restrict the initial hypotheses to A, B and A ∨ B. Observing output zero for (1,0,0) and one for (1,0,1) excludes every deterministic function of A and B alone. Adding C permits (A ∧ C) ∨ B. The two observations do not uniquely establish this particular formula. A regression test checks both rejection and the candidate's availability after feature access.

**Budget.** Every policy starts from the same 6–12–1 tanh parent fitted for 40 steps. Ten warm updates follow each answer. Evidence is noiseless. The neural function may express behaviors outside H₀. A symbolic rejection need not be a neural error.

## 3 · Active falsification

Numbers are rejections by ten new labels, out of 20 per column. No policy falsely rejected an in-family draw.

|Policy|Extra term|XOR|Interaction|Missing bit|Total / 80|
|---|---:|---:|---:|---:|---:|
|Random|5|20|3|15|43|
|Neural margin|14|20|10|17|61|
|Committee|12|20|1|15|48|
|Closed entropy|12|20|2|16|50|
|Consensus|2|19|1|14|36|
|Formal refutation|12|19|16|12|59|
|Hybrid|12|20|15|15|62|
|Low-error committee|17|20|18|18|73|
|Open entropy|20|20|20|17|77|

The formal policy enumerates current primes on the input cube. For each point it multiplies the number of covering primes still unrefuted by 0.1 plus posterior disagreement with the neural prediction plus one quarter of normalized nearest observed distance. Consensus prioritizes unanimity then conflict and novelty. Hybrid cycles formal, closed entropy and consensus. The 11-member committee samples surviving hypotheses. The low-error control uses all H₀ members within one error of empirical best. It is an agnostic heuristic, without a claimed theorem or literature benchmark.

Hybrid uniquely rejected 17 draws against five unique to entropy. The interaction stratum alone contributed +13 net detections. Missing-bit cases contributed −1. Hybrid exceeded margin by only one detection. Prioritizing consensus alone did poorly. An agreement region can be informative, but indiscriminately querying agreement wastes labels.

**Speed.** With nonrejections coded 11 and immediate rejections zero, the mean capped index was 6.76 for entropy, 5.88 for hybrid, 4.59 for the low-error committee and 4.05 for open entropy. This is not an estimate of uncensored time to detection. The primary bootstrap resampled paired parents within strata 10,000 times. Giving each distinct outside target equal weight yielded +14.91 pp versus entropy, −11.99 versus low-error and −16.96 versus open. These sensitivity intervals are exploratory.

## 4 · Expanding the grammar

A rejection unlocks an enumerated grammar of up to three terms of width at most three plus XOR and XOR-with-literal templates. Equal visible inputs with opposite labels unlock feature six for all 16 recorded examples and future inference. This is a simulated extra sensor. Access is counted separately and has no estimate of real acquisition cost. The grammar contains 1,160 visible functions or 6,631 after feature access.

On the final acquisition network we extract exact positive primes. For an observed false positive we may remove a covering term, specialize it by a literal, or split it into narrower alternatives. False negatives trigger alternative terms and pair interactions. The union of predefined and generated tables is common to all search orders. The first order favors low edge complexity, the second low prediction distance to the network over the pool. The third tries the edits first then prediction distance.

|Transcript|Rejected|Feature unlocks|Simple / near / edits successful|Full consistent|
|---|---:|---:|---:|---:|
|Entropy|50|15|6 / 44 / 41|49|
|Hybrid|62|10|2 / 48 / 47|58|

Success means zero disagreement with all disclosed labels within the first 32 ranked candidates. The evaluator computed error for the full union and replayed these prefixes. Check counts are simulated search effort, not wall-time savings. On hybrid evidence the respective totals were 1,952, 643 and 687 checks. Held-out errors for the returned prefix candidates were 31.35%, 9.78% and 10.18%. When no prefix solution existed we returned its least-inconsistent candidate and retained failure status.

**Why did the edits often do little?** Only 13 of 62 rejected hybrid parents produced distinct edits beyond the larger grammar, adding 127 tables across parents. On entropy evidence 21 of 50 added 385 tables. In neither cohort did an edit lower the minimum training error beyond the expanded grammar. The search often had no incorrect observed decision left to edit. It ran after acquisition, rather than at each transient failure. This design cannot exclude benefits from earlier proposals.

## 5 · Integration under incomplete knowledge

All six methods receive the hybrid acquisition transcript, including cases with no rejection. Use H₀ until rejection. Then use the enlarged union. Choose the lowest empirical error, breaking ties by distance to the network on the acquisition pool then fixed order. Four hybrid cases remained inconsistent even after expansion. Their approximate specifications are retained, never certified as matching all labels.

|Method|Inside|Extra term|XOR|Interaction|Missing bit|Outside mean|
|---|---:|---:|---:|---:|---:|---:|
|Full training|2.81%|12.50%|12.50%|3.44%|15.94%|11.17%|
|Replay|0.94%|11.88%|13.12%|3.12%|15.62%|10.94%|
|Distillation|0%|12.50%|3.12%|2.50%|14.69%|8.20%|
|Exact compilation|0%|12.50%|3.75%|2.50%|13.44%|8.05%|
|Residual|1.56%|11.56%|14.06%|3.44%|15.94%|11.25%|
|Hybrid output|0%|10.00%|3.12%|2.50%|14.38%|7.50%|

A new student learns teacher outputs on the pool. A residual model adds logits to the frozen acquisition model. Hybrid output uses symbolic agreement among all minimum-error candidates, falling back to replay. Learned arms receive 80 additional steps. The compiler uses one threshold per positive prime followed by OR. Its equality to the selected table holds on all 64 inputs. It does not certify the table as true. Direct and distilled outputs each disagreed with five disclosed labels in total. Hybrid output disagreed with none.

Outside H₀ the hybrid output improved by 3.67 pp over full training (exploratory paired 95% interval 2.11 to 5.31). Much of the difference came from XOR, explicitly included in the larger grammar. No attribution to formal query selection follows because every arm used the same transcript. Results condition on this particular acquisition policy.

## 6 · Probabilistic uncertainty outside H₀

An explicit finite mixture assigns prior mass 0.6 to H₀, 0.3 to the additional visible grammar and 0.1 to an independent fair label model. Within either grammar the prior is uniform over distinct functions. The arithmetic circuit sums products of exact agreement indicators. For n distinct noiseless labels the fallback likelihood is 2⁻ⁿ. The fallback predicts one half at a fresh point and memorizes disclosed labels. It retains support when both visible grammars are empty.

The fallback can also generate in-family functions. Its posterior is a component weight, not the exact probability that truth is outside H₀. After ten labels its mean across policies was 70.03% in missing-bit cases and below 0.5% in every other stratum. Abstaining or acquiring an additional feature is a plausible response to persistent disagreement, not a consequence of this number alone.

Across 9,000 policy-selected queries the closed predictor assigned zero probability to 383 observed answers. The mixture assigned zero to none. With likelihood clipped at 10⁻⁹, mean log loss was 1.857 versus 0.580 bits. Brier scores were 0.177 and 0.127. These are prequential scores on the same selected points. They are dependent across policies and do not estimate calibration on arbitrary natural data. After H₀ rejection the closed probability used likelihood weights proportional to 0.1 raised to excess errors.

**Limit.** The open entropy policy has a stronger structural prior. This comparison does not isolate the unknown component from the broader grammar. The larger family was designed with the departures in mind. The learner never receives the correct target index, yet the experiment remains bounded. No learned PSDD, real-world sensor or open-ended grammar discovery was tested.

## 7 · Scientific decision

**Retain three distinct claims.** Initial-family rejection is exact when the finite version space is empty. The hybrid policy improved rejection relative to closed entropy for these draws. A different, stronger committee and a prior supporting richer hypotheses both performed better. None of these results implies that formal reasons are necessary.

**Keep the negative result.** Editing the final classifier's prime terms did not improve empirical fit over the predefined expansion. The strongest near-term control is the prediction-distance ordering. Candidate agreement, exact synthesis and real semantic correctness are different obligations.

**For discussion with Professor Darwiche.** A neural classifier can already fit the observations that falsify a symbolic family. Which reason should guide expansion in this situation? One candidate object is the minimal set of observations that eliminates the symbolic family. This is a research question, not a tested method or an originality claim.

The raw policy histories, timed selection, detection indices, sensor unlocks, expansion counts, integration measures and errors are in the accompanying tables. See reproduction.md for file boundaries, seeds, audit details and limitations. No additional campaign or external contact was initiated.
