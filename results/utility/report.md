# Predicting individual repair value on unseen networks

**The preregistered selector failed the joint repair criterion.** Its eight examples beat minimality first, had an uncertain difference from random eight, and lost to the full verified pool in every paired seed. The predictor did identify higher-value examples when each was used alone. Preserve discovery, selection and repair as distinct objectives.

[Decision 042](../../docs/decisions/042-prospective.md) · [Reproduction](../../docs/utility-reproduction.md) · [Previous discovery and repair evidence](../mechanism/report.md)

## Primary comparison

Shifted accuracy averages two unseen shifts, both architectures and 20 paired transfer seeds. Each shift integrates all 64 nuisance assignments per assessment source. Effects are learned eight minus comparator in percentage points. Both intervals are 95% percentile intervals.

|Comparator|Effect|Seed interval|Seed × assessment source interval|Wins / 20|Holm p|
|---|---:|---:|---:|---:|---:|
|All verified|−4.43|−5.42 to −3.56|−5.70 to −3.29|0|0.00000572|
|Random eight|−0.59|−1.55 to 0.32|−1.70 to 0.52|8|0.252|
|Minimality first|+4.38|3.10 to 5.57|2.88 to 5.91|18|0.0000458|

Success required all three positive effects with adjusted two-sided p below .05. [Primary results](primary.json) include raw exact sign-flip probabilities under seed-level sign exchangeability. We resampled 20 complete seed blocks 50,000 times. A sensitivity analysis independently resampled those blocks and 112 shared assessment sources 5,000 times, retaining the entire paired rectangle and all completions. Training and repair source pools are fixed. Inference is conditional on those pools, this selector and these shifts. One randomized selection per parent limits precision. The random comparison leaves room for a modest effect in either direction.

### Performance and regressions

All figures are percentages. Correlated reversal was the worse shift for every evaluated checkpoint. Gain and loss measure adverse-shift probability mass newly correct and newly incorrect relative to the original parent. Fixed counts cover the full verified pool, pooled descriptively.

|Policy|Mean shifted|Correlated|Asymmetric|Aligned|Gain|Loss|Aligned loss|Fixed / 1,192|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Parent|54.28|41.72|66.84|99.98|0|0|0|0|
|Continuation|55.13|42.70|67.56|99.99|1.24|0.40|0.004|66|
|All verified|65.86|57.67|74.05|99.07|14.02|2.44|0.92|974|
|Random eight|62.02|52.91|71.14|99.04|11.24|3.49|0.95|712|
|Minimality first|57.06|46.01|68.12|99.67|7.17|4.39|0.32|591|
|Learned eight|61.44|52.06|70.82|99.26|10.20|3.04|0.72|651|

Learned eight corrected 319/320 selected examples, random 307/320 and minimality 320/320. Full-pool training corrected 974/1,192 (81.7%) and gave the highest mean shifted accuracy. It gave up 0.20 points of aligned accuracy relative to learned eight. A count of selected failures fixed would favor a different policy.

On original networks, learned / all / random / minimal achieved 56.13 / 60.88 / 57.04 / 52.07 percent. On deeper networks the corresponding values were 66.74 / 70.85 / 67.01 / 62.05. These are descriptive splits. The repair penalty was fixed throughout.

## Did the predictor learn anything?

![Individual and joint repair effects with paired seed intervals](comparison.png)

Only after recording primary outcomes did we train 1,192 separate singleton repairs. Average within-parent Spearman correlation between prediction and realized singleton utility was **0.367** (paired seed interval 0.293–0.437), positive in 36/40 parents. No ties occurred in stored predictions or utilities within a parent. Average ranks handle ties. All diagnostics weight parents equally and keep both architectures together when resampling seeds.

|Selection|Mean gain from one example over continuation, pp|Mean distinct sources per set|Sets with both classes|
|---|---:|---:|---:|
|All verified|1.38|14.88|100%|
|Random eight|1.47|6.80|97.5%|
|Minimality first|−0.15|5.63|92.5%|
|Learned eight|2.27|4.90|72.5%|

Averaging isolated outcomes within each selection, learned beat random by **0.80 points** (0.52–1.08). The same examples trained jointly gave the primary −0.59 point estimate. These endpoints answer different questions. Each isolated repair gets a full normalized update budget for its single witness. Joint training shares the loss across witnesses. Summing individual gains would be unjustified.

Source and class coverage are exploratory observations after scoring. Repeated anchors may create redundant gradients. Class imbalance, normalization and optimization could also contribute. This comparison cannot identify a cause. Any coverage-aware selection rule needs a fresh protocol and holdout. No tuning followed this result.

## Scope and costs

We trained 24 development and 40 transfer parents from scratch. The halves share the generating rule and widths, with disjoint sources and seeds. A fixed ridge model learned from 783 development singleton repairs. Transfer rankings and all five branches per parent were locked before scoring. Each policy saw the same 287,594 admissible local model queries across parents and 6,587 proposals out of 7,680 slots. The 1,192 verified examples included 910 inclusion-minimal flips. Unused slots and source-changing proposals contributed no training examples. Minimality holds over the allowed radius-three neighborhoods under the deployed integer network. Exact finite integration gives a score on these sources. It gives no guarantee about another population or repair optimality.

All arms shared discovery, feature extraction, training draws, 40 optimizer steps and 192 padded candidate slots per step. The full arm activated 13–55 examples per parent (mean 29.8). The three eight-example arms activated exactly eight. This matches candidate access and dense repair computation while varying the number of contributing examples as required by the full-pool comparator. Only the three top-eight policies match active count. The learned approach additionally requires offline fitting. End-to-end development costs differ.

Logged single-thread CPU trial times totaled 20.03 s development and 6.71 s transfer, including 0.665 s shared transfer acquisition and features. Aggregate transfer fit and checkpoint times were 0.615 s all, 0.603 random, 0.588 minimal, 0.584 learned and 0.583 continuation. Subsequent singleton diagnostics took 33.68 s. Timers exclude separate audits, primary scoring, reporting and failed attempts. Small timing differences are descriptive.

This is one synthetic transfer experiment. The earlier paired discovery counts remain 68 versus 23 and 56 versus 8. Here every arm used the same mixed discovery method. No comparison ranks discovery algorithms end to end. Neither the 634 historical singleton repairs nor the 1,192 new ones are independent replicates. No official or sealed benchmark was accessed. Both paid campaigns remain disabled.

[Parent outcomes](policies.csv) · [Per-source arrays](by_source.npz) · [Individual outcomes](singletons.csv) · [Parent diagnostics](diagnostics.csv) · [Derived statistics](descriptive.json)
