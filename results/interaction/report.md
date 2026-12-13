# Stage A · How counterexamples interact during neural repair

12 December 2026 · [Frozen Decision 043](../../docs/decisions/043-conditional-utility.md) · [Replay and integrity record](../../docs/interaction-reproduction.md)

## Decision

**Terminate this progression. The evidence does not justify Stage B under Decision 043.** Both experiments had 12 complete paired seeds, above the minimum of eight each. The rule required at least four distinct seeds with an absolute interaction strictly above 0.5 accuracy points in either architecture after six examples were already selected. Only **203, 209 and 210** qualified. All three interactions were negative. The source intervention and early interactions cannot override this gate. [Machine-readable decision](decision.json)

## Established within these development networks

The same candidate can add value in one context and reduce it in another. For each parent we drew one pair x,y and evaluated both an empty context and a context of six other examples. The statistic I is the difference between x's marginal gain after adding y and its gain before adding y. Equivalently it is joint gain minus the two separate gains, each measured from the same context. Units are percentage points of deployed accuracy on the exact development mixture. Every set starts from its own unchanged parent.

![Every sampled interaction by architecture and context](interactions.png)

|Interaction property|Empty context|Six-example context|
|---|---:|---:|
|Mean I, 95% seed interval|+0.306 [−0.172, +0.810]|−0.196 [−0.373, −0.038]|
|Individual range|−1.852 to +4.009|−1.768 to +0.485|
|Strict positive / zero / strict negative|16 / 0 / 8|9 / 0 / 15|
|Weak diminishing returns, I ≤ 0|8/24|15/24|
|I > +0.5|9/24, 37.5% [20.8, 54.2]|**0/24, 0% [0, 0]**|
|I < −0.5|5/24, 20.8% [8.3, 33.3]|3/24, 12.5% [0, 25.0]|
|At least one negative marginal|17/24, 70.8% [58.3, 83.3]|19/24, 79.2% [66.7, 91.7]|
|At least one marginal below −0.5|15/24, 62.5% [41.7, 83.3]|4/24, 16.7% [4.2, 29.2]|
|Registered joint rescue / joint harm|0 / 0|0 / 0|

The primary descriptive endpoint was the late positive fraction above 0.5. Its bootstrap interval collapses because all observed blocks were zero. Rare positive interactions remain possible. The paired late minus early mean was −0.502 points [−0.987, −0.024]. A small negative average can coexist with too few individual threshold crossings. The gate concerns the latter.

Eighteen of 24 parents had a strict violation of diminishing returns somewhere in the sampled sets. Twenty-three had at least one negative marginal. Those are finite counterexamples to the respective assumptions on those parents. They preclude relying on a general monotone submodular guarantee here. Sampling two contexts per parent cannot certify either property elsewhere. No exact additivity ties occurred. A negative interaction alone cannot establish duplication.

### Concrete cases

All gains below are relative to the indicated starting context. These examples illustrate mechanisms compatible with the measurements. They were chosen after scoring.

|Seed and network|Context|x alone|y alone|Together|I|Interpretation|
|---|---|---:|---:|---:|---:|---|
|202 original|Empty|+0.027|+0.521|+1.108|+0.560|Both helped and the joint gain exceeded their sum.|
|212 original|Empty|−1.988|−2.832|−0.811|+4.009|Large positive interaction still left a loss.|
|203 original|Six|+0.316|+0.566|+0.372|−0.510|Different sources. Adding x after y lost 0.194.|
|209 original|Six|+3.276|+2.369|+3.877|−1.768|Same source. Both remained useful, with partial overlap in gains.|
|210 deep|Six|+0.639|+0.453|+0.040|−1.052|Same source. Either addition after the other reduced accuracy.|

Both same-source pairs sampled in A1 crossed the late negative threshold. Only one of 22 different-source pairs did. This is exploratory, based on two same-source observations and confounded by identity and difficulty. It motivates no causal conclusion. Changing set size also redistributes the normalized loss across existing examples. The registered rescue and harm flags required a joint gain above +0.5 after two nonpositive gains or a joint loss below −0.5 after two nonnegative gains, respectively. Neither occurred.

### Architecture differences

|Estimate in points|Original|Deep|Deep minus original|
|---|---:|---:|---:|
|Mean early I|+0.773 [0.147, 1.513]|−0.160 [−0.759, 0.474]|−0.933 [−1.785, −0.063]|
|Mean late I|−0.216 [−0.557, 0.046]|−0.176 [−0.381, −0.009]|+0.040 [−0.305, 0.453]|
|Late minus early|−0.989 [−1.719, −0.321]|−0.016 [−0.638, 0.544]|+0.973 [0.108, 1.830]|
|New-source replacement under standard training|−0.008 [−0.497, 0.374]|+0.575 [−0.039, 1.266]|+0.583 [−0.064, 1.294]|

Seven original and two deep parents exceeded +0.5 early. Both architectures had small negative late means. Two original and one deep parent crossed −0.5 late. The early architecture contrast is descriptive. Candidate pools and sampled pairs vary with the parent, so depth alone cannot be assigned responsibility.

## Causal ablation and unresolved mechanism

A2 used 24 matched seven-example contexts. We held six fillers and a mate fixed, then added either another example from the mate's anchor or one from a new anchor. The alternatives matched class, edit length and inclusion minimality. Every new-source set gained exactly one distinct anchor at fixed size eight. We ran both potential replacements with and without the prescribed gradient projection.

|Paired intervention contrast|Mean points|95% seed interval|
|---|---:|---:|
|New minus repeat, standard|+0.283|−0.173 to +0.714|
|New minus repeat, projected|+0.283|−0.173 to +0.714|
|Projection on repeated pair|0|0 to 0|
|Projection on new pair|0|0 to 0|
|Difference in differences D|0|0 to 0|

The replacement effect was positive on nine paired seeds and negative on three. Its uncertainty includes zero. The intervention estimates the effect of this particular replacement policy. It also changes which individual is trained. New minus repeated examples differed by +0.301 in wrong-class margin, +0.316 in anchor margin, −0.070 points in predicted singleton gain and +0.577 points in realized singleton gain on average. [Residual differences](factorial.csv)

**The conflict manipulation was uninformative.** Projection required a negative gradient dot product. It activated on 0 of 960 repeat and 0 of 960 new intervention steps. There were no zero-norm fallbacks. The minimum pair cosine across all logged steps was +0.192. Each standard checkpoint matched its projected counterpart byte for byte. The zero D and zero-width interval follow from identical realized updates. The effect of relieving actual conflict remains unknown.

Initial mean cosine was 0.775 for repeat and 0.427 for new, a change of −0.348 [−0.408, −0.289]. Every focal pair necessarily shared class through the mate and matching design. Lower positive alignment and negative conflict are different conditions. This design cannot resolve conflict involving other classes, other members of the set or replay. The registered criteria for conflict relief failed. No match was relaxed.

## Statistical scope and accounting

We used 12 paired development seeds 201–212 with two architectures each, averaging both architectures within each seed. Intervals are descriptive 95% percentiles from 50,000 whole-seed bootstrap draws using stream 90. Both contexts, factorial cells and architectures stay together. The effective sample is 12 blocks. The 48 interaction measurements and 3,840 logged gradient steps are dependent. No multiplicity-adjusted architecture or subgroup claims. Shared synthetic sources, a single random draw per parent and reuse of development models limit extrapolation. The study did not test predictability on new networks.

All 216 authorized fits completed once, comprising 120 A1 and 96 A2 fits, 8,640 updates and zero new parents. Logged fit times totaled 14.73 CPU seconds and 14.80 wall seconds including A2 direction serialization. The guarded loop took 15.33 wall seconds including checkpoints. The successful separate audit took 8.32 seconds. Timings exclude preparation, the stopped scoring attempt and reporting. The audit corrected a Boolean counting error before any score release and used unchanged checkpoints. No material protocol change. No Stage B, Stage C, paid or sealed evaluation.

[All edges and signed interactions](diamonds.csv) · [Seed blocks](seeds.csv) · [Intervals and signs](statistics.json) · [Mixture, aligned and adverse scores](scores.csv) · [Matched candidates](pairs.csv) · [Step diagnostics](steps.csv) · [Audit log](audit-log.md)
