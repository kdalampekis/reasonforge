# ReasonForge scientific synthesis and claims audit

12 December 2026 · Evidence through [Decision 043 closure](decisions/043-closure.md) · [Experiment catalog](experiment_catalog.md)

**Finding a valid failure, choosing examples to train together and preserving correct behavior are distinct decisions.** In ReasonForge's finite Boolean tasks, inclusion-minimal flips increased the yield of valid failures under a fixed review budget. That discovery advantage did not consistently carry through to repair. Training outcomes depended on the examples used together and on which previously correct decisions the optimizer preserved.

This is the strongest supported contribution across the studies. It is a set of controlled comparisons and finite counterexamples. The project has yet to establish a generally superior end-to-end repair system or an advantage from adaptive agents.

## How to read the evidence

|Decision|Question|Unit and scope|
|---|---|---|
|[039](decisions/039-mechanism.md)|Which edits find failures, and which loss improves repair?|20 paired training seeds, two widths, one finite 14-bit task. Deep expected discovery yield and deep preservation were the two primary contrasts.|
|[042](decisions/042-prospective.md)|Do pre-repair scores transfer from single examples to sets?|24 development parents, then 20 fresh paired seeds on a 16-bit variant with disjoint sources and two new synthetic shifts. Rankings and checkpoints froze before scoring.|
|[043A](decisions/043-closure.md)|Does a candidate's contribution depend on the set?|Reuse of the 24 development parents from 042, giving 12 paired seeds. A mechanism study with no external prediction test.|

Intervals below are reported 95% paired seed bootstrap intervals unless specified. Sources, architectures, candidates and branches sharing a seed are repeated measurements. These studies share design choices and related synthetic tasks. Their counts cannot be pooled into independent replications. In particular, 043A supplies no additional confirmation sample for 042.

## Claims supported by the evidence

### 1. Formal minimality improved discovery at a fixed validation budget

Both policies searched the same 469 nonidentity radius-three edits per anchor and could validate one. The control matched the distribution of edit lengths and drew a random prediction flip of that length. Across 320 slots per architecture, inclusion-minimal flips yielded **68 versus 23** valid failures on original networks and **56 versus 8** on deeper networks. The expected advantage per 16 slots was +1.88 [1.60, 2.15] and +2.37 [2.03, 2.72], respectively. Both expected contrasts favored minimality in every seed. The prespecified deep contrast had Holm-adjusted p = 0.00000381. [Paired evidence](../results/mechanism/paired.csv) · [Anchor data](../results/mechanism/anchors.csv)

An inclusion-minimal flip has no admissible flipping proper subset. It need not be globally shortest or preserve the true class. The separate validator checked the deployed decision and source identity. In the [earlier margin audit](../results/iteration/report.md), the opposing-margin winner changed the true class on all 14 original paired hits. The minimal-flip rule alone reproduced the full formal policy's hit count. This narrows the claim to the tested ranking rule. It does not isolate an incremental benefit of explanation certificates, defeat semantic-filtered search or establish a runtime advantage.

### 2. Discovery yield and training value can rank examples differently

Among anchors admitting both kinds of validated edit, same-size matched sets on deeper networks yielded 74.58% reversed accuracy for minimal examples and 76.70% for nonminimal examples. The paired contrast was −2.11 points [−3.46, −0.80]. On the original architecture it was −0.17 [−1.21, +0.82]. Matching restricted eligibility and left differences in coordinates and margins. This secondary comparison cannot rank complete discovery pipelines. [Matched design and exclusions](../results/mechanism/report.md)

In the separate prospective study, the frozen predictor's mean within-parent singleton rank correlation was 0.367 [0.293, 0.437]. Its selected examples beat random by +0.80 points [0.52, 1.08] when trained separately. Trained jointly, learned eight minus random eight was **−0.59 [−1.55, +0.32]**. The latter leaves the direction uncertain. Learned selection beat minimality first by +4.38 [3.10, 5.57]. The individual measurements were diagnostic and came after the primary results were locked. [Study report](../results/utility/report.md) · [Primary tests](../results/utility/primary.json)

The full pool had the highest mean shifted accuracy, 65.86%, followed by random eight at 62.02%, learned eight at 61.44% and minimality first at 57.06%. It beat learned eight on all 20 paired seeds by a mean 4.43 points [3.56, 5.42]. Only the learned-versus-control comparisons were primary. All arms shared acquisition, dense repair tensor shapes and 40 updates. **The full pool activated 13–55 examples per parent, averaging 29.8.** These means do not establish superiority at equal active count. The learned policy also incurred offline fitting costs. [Per-parent outcomes and budgets](../results/utility/policies.csv)

### 3. Preservation changed the balance of corrections and regressions

On deeper parents, verified error replay gained 7.65 points [4.71, 10.86] over continuation on the reversed distribution. Adding logit preservation to the same pool gained a further **1.02 points [0.16, 2.02]**, Holm-adjusted p = 0.0410. On 816 reversed assignments the penalty prevented 21.20 regressions while giving up 12.85 corrections per seed on average. Both treatments fixed every supplied deep witness. These counts explain the change in net accuracy. They do not identify a unique training mechanism.

On original parents, preservation cost 0.61 reversed points [0.12, 1.19] while improving aligned and uniform behavior. The deeper component ablation favored preserving the margin over the common offset. A universal benefit, exact invariance or a causal effect of architecture alone would exceed this evidence. [Loss ablations and accounting](../results/mechanism/report.md)

### 4. Marginal repair value can change sign

The [Stage A measurements](../results/interaction/diamonds.csv) supply finite violations of monotonicity in 23/24 parents and diminishing returns in 18/24. For example, on deep seed 210, adding either candidate to six existing examples improved accuracy by 0.639 or 0.453 points. Adding both improved it by only 0.040. Either candidate hurt once the other was present. On original seed 209 both still helped in combination despite a negative interaction. A negative interaction alone cannot distinguish partial overlap from harmful interference.

The mean signed change between contexts was −0.502 points. With one sampled pair per parent and only two context sizes, this cannot establish that interactions generally fade. Changed normalization also changes the weights of existing examples. The projection condition never fired, leaving gradient conflict unresolved. Only three of 12 seeds crossed the late threshold. Four were required. [Closure and unresolved mechanisms](decisions/043-closure.md)

## External validity and negative controls

**Vision gives a related observation with different methods.** On development images a probabilistic ranking found 16.2 versus 6.30 expected random intact errors per 64 reviews on Waterbirds, 24.0 versus 14.15 on Oxford-IIIT Pet and 27.2 versus 16.40 on CIFAR-10. Readout repair used additional labels. On CIFAR-10, overall accuracy fell from 72.74% to 71.64% and worst-class accuracy from 51.14% to 48.23%. On Waterbirds, worst-group accuracy rose from 10.67% to 20.00%, while overall accuracy moved from 89.83% to 89.66%. The smallest development group had only 15 images. Privileged background supervision remained a separate historical oracle. [Vision methods and limits](../results/depth/report.md) · [Readout measurements](../results/depth/vision.csv)

This supports measuring discovery and repair separately on real images. It does not replicate the synthetic minimality contrast. Finite image-mask checks certify decisions over the enumerated operators. They do not certify that an edited image retained its semantic class or that the discovered dependency was background.

**The agent benchmark can detect harmful switching.** Conditional on first-round success, repeating the specialist's initial action would have achieved 25/25 reachable second-round hits. The specialist achieved zero, memory achieved 18 against 25 for repetition, and the successful generalist episodes also had no positive headroom. This ceiling concerns the historical successful episodes and the specified comparator. It cannot establish that feedback, memory or stronger models lack value. [Feedback replay](../results/mechanism/feedback.csv) · [Comparator and eligibility](mechanism-reproduction.md)

## What remains open

|Unresolved claim|Evidence needed before making it|
|---|---|
|Formal discovery improves real-world yield beyond sparse controls.|A genuinely different task and model with independently defensible label preservation, identical candidate access and matched validation budgets.|
|A discovery policy produces a better repaired model end to end.|Comparable search, validation, active training and optimization budgets, with both shifted gains and regressions reported.|
|An interaction mechanism explains poor joint selection.|Independent variation in context, weight normalization and example identity, plus evidence that the proposed intervention changes the targeted mechanism.|
|Adaptation improves scientific outcomes.|Episodes with measurable unused opportunities after first-round success and higher absolute yield than strong deterministic policies.|

The most informative external validation target is the first question. The existing image results justify caution about semantic validity and small groups. This is an evidence standard for a future decision. The experimental program is paused, all 79 families remain intact, and no benchmark, campaign or further stage is authorized here.
