# Decision 043 closed after Stage A

12 December 2026 · Final owner disposition · Z2 and Z3

**Stage A is accepted as complete. Progression ends here.** Stage B (conditional prediction) and Stage C (external evaluation) remain unauthorized. Paid campaigns remain disabled. The owner paused expansion of the research program. This disposition authorizes no further runs, new families or sealed evaluation. It supplements the [frozen registration](043-conditional-utility.md) without changing it.

## Basis for closure

Both analyses had 12 complete paired development seeds, meeting the separate support minima of eight. For progression at least four distinct seeds needed an absolute interaction **strictly greater than 0.5 percentage points** in the six-example context on either architecture. Only three qualified.

|Seed|Architecture|Interaction, points|
|---|---|---:|
|203|Original|−0.5105|
|209|Original|−1.7680|
|210|Deep|−1.0523|

All three were negative. No parent met the positive threshold in the late context. The threshold concerns the number of affected seed blocks. Early effects, the mean contrast and the factorial results cannot substitute for it. The proposed conditional predictor **is not justified under this registration**. Its predictive performance was never tested.

## Established findings

- In the tested repair procedure, 23 of 24 parents had a negative marginal gain somewhere in the sampled sets. Eighteen had a strictly positive interaction, violating diminishing returns. These finite counterexamples invalidate a universal assumption of monotonicity or submodularity. They cannot establish either property for parents without a sampled violation.
- For the same sampled pair within each parent, the mean signed interaction changed by −0.502 points from empty to six-example contexts (95% paired seed bootstrap interval −0.987 to −0.024). The original and deep means differed most in the empty context. A change in signed mean does not measure the disappearance of interactions. Substantial negative effects remained.
- With eight active examples, replacing a repeated source with a matched new source changed accuracy by +0.283 points on average [−0.173, +0.714]. The contrast estimates this replacement policy, which also changes example identity.
- **The gradient manipulation failed to activate.** Zero of 1,920 intervention steps met the negative-dot-product condition. All 48 standard and projected checkpoint pairs were byte-identical. The observed zero difference in differences is uninformative about the effect of relieving actual gradient conflict.

## Unresolved questions

How often do these effects occur across other candidate draws, context sizes, tasks and architectures? How much reflects changing per-example weights, overlapping information or interference? Would an intervention that actually changed conflicting gradients improve behavior? The study sampled one pair in two contexts per parent. It cannot answer these questions or establish a general trend with set size.

## Preservation record

All 216 approved fits and 8,640 updates are accounted for. No repair was repeated after the [scoring correction](../../results/interaction/audit-log.md). Commit `2162786` records the completed analysis. At closure the registration digest, six audited release hashes, 745 local Stage A file hashes and 855 predecessor development file hashes matched. Local checkpoints remain outside Git. No new model fitting or evaluation was performed for closure.

[Decision record](../../results/interaction/decision.json) · [Full report](../../results/interaction/report.md) · [Raw contrasts](../../results/interaction/diamonds.csv) · [Fit manifest](../../results/interaction/fits.json) · [Replay and code provenance](../interaction-reproduction.md) · [Scientific synthesis](../scientific-synthesis.md)
