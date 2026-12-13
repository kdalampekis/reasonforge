# Decision 044 · External discovery on speech and receipts

13 December 2026 · Exploratory E01–E30 · [Owner scope](authorization.md) · [Original register](../../proposals/044/experiments.csv) · [Reproduction and integrity](reproduction.md)

**Closed after Waves I–IV by owner decision.** Waves V and VI remain unauthorized. See the [closure and correction](closure.md), [novelty audit](positioning.md) and [original report](report-as-run.md). This clarification changes no registered measurement.

The receipt study found reproducible wrong values under edits that retained every original pixel. It established a concrete benefit of checking *all* subsets when certifying minimality. It did **not** establish an independent discovery-yield advantage. All six nomination rules reached the same eight affected documents. Speech lacked independent evidence that listeners could still recover the command. Neither result warrants opening a holdout.

## What the campaign established

|Question|Result|Evidence boundary|
|---|---|---|
|Can a benign digital layout change cause a wrong extraction?|31 nonempty wrong outputs across 465 edited source–pipeline cases in the four-margin census. All 31 independently reconstructed edits reproduced the same wrong output.|Eight receipts, 11 distinct document–wrong-value pairs. The unit of truth is the digit string in the designated CORD field.|
|Did exact minimality reach more failures?|No observed difference in affected documents at one nomination per source and engine. The six policies each reached 2/9 Vision and 6/22 Tesseract cases.|Every observed nonempty wrong-value flip passed the digital transport check. The outcome saturated by construction once a flip existed. No human review rate was measured.|
|Did full subset verification matter?|Four apparent minima under single deletions had smaller failing subsets. All four came from one receipt.|A finite counterexample to single-deletion certification for this predicate. Its prevalence elsewhere is unknown.|
|Did the speech perturbations uncover semantic failures?|The fixed-time matcher changed 20/64 decisions and dynamic time warping changed 23/64.|No blinded perception evidence. Verified speech yield is unavailable.|

The strongest evidence against a broad ReasonForge claim is that **simple ordering recovered the same sources, and full formal ranking had no remaining advantage to demonstrate on this task**. This is a limitation of the observed comparison. It cannot establish equivalence under another distribution, scarce human review or genuinely competing semantically invalid edits.

## Receipt evidence

### Eligibility, model quality and independent truth

The [CORD v2 training shard](https://huggingface.co/datasets/naver-clova-ix/cord-v2) supplied 200 receipts. Of these, 159 passed the one-total, key and digit-format rules. Seven lacked a unique target line, 17 failed the key filter and 17 failed format or agreement. These are screen exclusions, not adjudicated annotation errors. The source had 199 distinct RGB hashes, 122 key-layout signatures and 120 connected groups after joining layout and near-image matches. The largest group contained 20 records. Retaining the first eligible representative per group left 93. Grouping is a proxy for template dependence. Merchant identity and independence from excluded sources could not be established.

Two local OCR engines used the same fixed parser. It seeks a total-like line, rejects some confusable labels and falls forward up to two lines for a numeric string. The reference came from the dataset's structured total and matching annotated value tokens. Those two views share annotation provenance. They are external to the search algorithm, but they are not two independent annotators. The key filter also shares the parser's vocabulary. Search saw model outputs. Evaluation used an exact source crop check and a separate array-padding implementation for all nonempty errors. A planted nonwhite margin pixel failed the contract on every screened page.

|Clean outcome|Apple Vision accurate|Tesseract 5.5.2 LSTM|
|---|---:|---:|
|Correct / 93|9 (9.7%)|22 (23.7%)|
|Wrong nonempty|42|11|
|No extracted value|42|60|
|Reference digit string present among recognized numbers on wrong outputs|40/42|2/11|
|Wrong output matching another annotated amount|17/42|2/11|

Only four receipts were correct for both engines. The paired clean accuracy difference, Vision minus Tesseract, was −14.0 points [−23.7, −4.3]. The 31 eligible source–engine pairs cover 27 documents. Low clean accuracy and frequent omissions make basic extraction failures a serious competing explanation for apparent vulnerability. This benchmark is weak evidence about sophisticated search on reliable systems. All subsequent rates condition on clean success. They do not measure population-level reliability or isolate an architecture effect.

The same parser recovered **90/93** totals from privileged annotated lines. A reference amount frequently appeared in Vision's numeric tokens despite a wrong selection. Field association and line ordering are plausible contributors. A matching string can occur elsewhere on the same page. Indeed, 55/93 references were repeated in other annotated amount fields. The privileged input also changes segmentation, reading order and recognition. This is insufficient to assign causal responsibility to OCR or field semantics.

### Exact discovery and the counterexample to a shortcut

Each bit adds a white margin equal to 8% of the corresponding page dimension, rounded upward. Bits 1, 2, 4 and 8 represent left, top, right and bottom. A hit is a **different nonempty digit string** from the correct clean output. Empty values are tracked separately. A minimal mask hits and no proper subset hits. All 16 states per pair were evaluated. We checked the subset criterion via bit inclusion and submask traversal.

![Exact receipt lattice and prefix simulation](evidence/discovery.png)

**Correction to the scope of the minimality result.** The registered predicate was *any nonempty output different from the correct clean digit string*. For that predicate, immediate deletion accepted 25 masks across both engines and full checking accepted 21. All four rejected masks were on receipt 150, a single Tesseract-plus-parser case. The figure colors every nonempty error alike.

**A specific output gives a different answer.** The [saved prediction digests](evidence/tables.jsonl) distinguish the following cases. Letters denote two different extracted digit strings. Absence counts as neither.

|Margin masks on receipt 150|Recorded result|Digest prefix|
|---|---|---|
|0, 5, 10|Correct|7d9a4f40|
|1, 2, 4, 8|Wrong A|876c9b16|
|3, 6, 9, 12, 15|Absent|Empty marker|
|7, 11, 13, 14|Wrong B|2ac9a674|

For mask 7, the immediate subsets 3, 5 and 6 give absent, correct and absent. Singletons 1, 2 and 4 all give A. They refute minimality for *any nonempty error*, yet none reproduces B. In fact, **all four triples are inclusion-minimal for B** because no smaller mask produces B. This is a retrospective reading of the recorded outputs, not a prespecified target-specific comparison. There is no campaign-wide target-specific count in this study. The example illustrates an established limitation of single-deletion checks on nonmonotone predicates. It establishes no new theorem or extra discovery yield.

|Four-margin table|Vision|Tesseract|
|---|---:|---:|
|Nonidentity evaluations|135|330|
|Correct / absent / wrong|126 / 7 / 2|138 / 163 / 29|
|Exact minimal masks for any nonempty error|2|19|
|Affected pairs|2/9|6/22|
|Affected share, descriptive 95% interval|22.2% [0, 55.6]|27.3% [9.1, 45.5]|

The identity and every eligible edit passed the digital transport check. Twenty-one of 31 wrong outputs retained a numeric token matching the reference. Four wrong outputs matched an alternate annotated amount. None of this verifies currency, a transaction record, human legibility after resizing or a physical recapture.

### Review and query efficiency answer different questions

On the shared table, uniform inclusion-minimal selection, same-length random selection, shortest flip, uniform flip, greatest digit edit distance and least added area had identical source yield. Of 31 slots per rule, eight nominated a replayed nonempty error and 23 had none. The observed paired difference was zero in every case. This ceiling makes an all-zero bootstrap contrast uninformative. Reviewers were never recruited. The measured quantity is nomination coverage.

The limited-query diagnostic reveals entries of the same table in different orders. Each column below is the number of source–engine pairs with at least one nonempty error after the indicated number of edited calls, plus a common clean decision. Verification calls are reported separately. These are simulated prefix counts, not measured live search latencies. The ascending-cardinality order certifies the first hit because all smaller masks have been checked. An area ordering or other heuristic can select the same hit without using that certificate.

|Engine and order|1|4|8|15|
|---|---:|---:|---:|---:|
|Vision, cardinality|1|2|2|2|
|Vision, area|0|2|2|2|
|Vision, greedy displacement|1|2|2|2|
|Vision, uniform|1|1|2|2|
|Tesseract, cardinality|3|5|6|6|
|Tesseract, area|3|5|6|6|
|Tesseract, greedy displacement|3|5|5|6|
|Tesseract, uniform|2|3|6|6|

At four calls, cardinality beat this one uniform draw on one Vision and two Tesseract sources, with no reverse wins. Paired differences were +11.1 points [0, 33.3] and +9.1 [0, 22.7]. **Exploratory check after seeing the fixed draws.** Exact averaging over uniformly ordered masks changes expected four-call uniform coverage to 0.53/9 and 4.46/22, versus 2/9 and 5/22 under cardinality. The Tesseract difference falls to +2.47 points [−7.64, +12.51]. Chance ordering matters. At four calls, area and greedy also covered the same number of sources as cardinality. No advantage over a tuned gradient or opposing-logit policy was tested. The OCR pipelines exposed neither comparable gradients nor class logits.

### Repeat layouts and adverse controls

The same 31 clean-correct pairs were placed at four corners of two white canvases. A disconnected “COPY” stamp was separately applied to each canvas. The stamp is a synthetic nonfinancial distractor. Its impact on perceived authenticity is unknown. Only the plain white arm qualifies for the pixel-transport result.

|Family|Engine|Correct|Absent|Wrong|Sources with a wrong value|
|---|---|---:|---:|---:|---:|
|White canvas|Vision|63|8|1|1/9|
|White canvas|Tesseract|59|106|11|3/22|
|Synthetic stamp|Vision|55|16|1|1/9|
|Synthetic stamp|Tesseract|63|106|7|2/22|
|Lossy transformations|Vision|33|2|1|1/9|
|Lossy transformations|Tesseract|71|7|10|5/22|

The stamp changed the within-source wrong-value fraction by 0 points [0, 0] on Vision and −2.27 points [−6.82, 0] on Tesseract. Vision omissions increased from eight to sixteen. A reduced wrong-value rate alone can obscure failures to answer. Among 124 lossy probes, blur, contrast, shear and noise respectively gave 2, 2, 3 and 4 wrong strings. All have **unknown transformed semantic validity**.

Of the 248 plain placements, 124 duplicate a Wave II engine–document–image tensor and nine wrong outputs overlap. Across both white-canvas studies there are 589 unique edited engine–document–image inputs with 34 wrong values. These counts are descriptive. They are not 589 independent cases or a second replication.

The arithmetic check on all 200 training records matched the annotated total in 109 of 113 parseable cases and disagreed in four. The remaining 87 were unresolved under the simple subtotal, tax, service and discount formula. Annotated item prices summed to subtotal in 115 cases, disagreed in 11 and were unresolved in 74. No amount was relabeled using arithmetic. Refunds, rounding, unparsed fees and item multiplicity can all defeat a naive check.

## Speech evidence and gate

[Google Speech Commands v2, training-only mirror](https://huggingface.co/datasets/pollen-robotics/speech-commands-v0.02) supplied four training shards. After examining their label distribution, we selected eight, left, two and right. Each word had five reference and sixteen evaluation speakers. All 84 speaker identifiers and PCM hashes were distinct within the sample. Spectral fingerprints screened near duplicates. This was a small, ordered sample with one target word per shard, not a random four-word benchmark. Recording conditions and shard effects could confound estimates.

|Fixed reference matcher|Clean label agreement|15 dB noise agreement|Lost / gained|Paired change in points|
|---|---:|---:|---:|---:|
|Fixed-time spectral cosine|43/64|41/64|10 / 8|−3.13 [−15.63, +9.38]|
|Cepstral dynamic time warping|39/64|31/64|13 / 5|−12.50 [−25.00, 0]|

These are algorithmic feasibility checks with no training. Template matching does not establish performance of modern neural recognizers. A dataset label describes the source recording. The changed clips had no independent listening verdict. The noise screen belongs to E02/E04. No Wave III sweep, physical replay or human assessment followed.

## Statistical and resource accounting

All results are exploratory. Intervals are 20,000 percentile resamples with seed 4427 over speakers or representative receipt groups within engine, preserving paired conditions. The clean engine comparison pairs the same 93 groups. No pooled inference treats masks, repeated captures or the two OCR pipelines as independent replicates. The two engines have different eligibility populations. No multiplicity-adjusted or population claim follows from these intervals.

|Ledger|Calls|Replay included|Timed call wall seconds|Cap|
|---|---:|---:|---:|---:|
|Speech screen|256|0|0.408|256|
|Receipt screen|218|32|43.809|256|
|Wave II tables|527|31|105.722|1,000 per policy|
|Wave IV extension|682|31|139.035|2,000 per policy|

Total **1,683 actual calls**, 288.974 timed call seconds. Even charging the two receipt batches six times gives 7,728 equivalents against the 36,512 aggregate ceiling. Independent Wave II replay accounted for 10.96 seconds and Wave IV replay for 10.39. The two subset checks plus local deletion took about 62 microseconds in the archived run, excluding table construction. This is a tiny four-variable domain. No scalability claim follows. Timers exclude preparation, conversion, startup, download and analysis. Per-process CPU and peak memory were not instrumented. There were zero unmatched reservations, timeouts, engine exceptions, backward passes, optimization steps, repairs, reviewer minutes or paid requests. Human cost efficiency is undefined. [Call logs and checksums](reproduction.md)

## Experiment register disposition

|ID|Result and boundary|
|---|---|
|E01|Training objects and published hashes verified for CORD and Speech Commands. SROIE remained an unused alternative. No independent holdout overlap guarantee.|
|E02|Two OCR pipelines and two nonparametric acoustic matchers screened. No calibrated confidence or trained architecture comparison.|
|E03|Four native margin switches mapped exactly. Signal changes were specified digitally, with perceptual equivalence unresolved.|
|E04|93 planted margin corruptions rejected. Digital replay passed. Speech noise controls retained source labels only.|
|E05|Existing structured and value-line references agreed under the receipt filter. Speech adjudication infeasible. No reader agreement measured.|
|E06|Connected proxy groups reduced 159 eligible records to 93. Audio kept 84 distinct speakers. No merchant, session or microphone certification.|
|E07|496/496 four-margin states passed pixel transport. 31/31 nonempty errors reproduced. No general solver-to-physical result.|
|E08|All six nomination policies tied on 8/31 slots.|
|E09|Complete four-bit census and prefix coverage measured.|
|E10|Score-free displacement control only. Comparable logits and gradients unavailable.|
|E11|Shared-table nominations separated from simulated query prefixes. Review ceiling observed.|
|E12|Four false minima for any nonempty error on receipt 150. All four are minimal for their own specific output B.|
|E13|Query curves and actual per-call costs archived. No blind review times or live optimizer race.|
|E14|Two fixed engines with only four common clean successes. No independent parent training or seed replication.|
|E15|Additive noise pilot stopped at feasibility. No independently validated noise sweep.|
|E16|Room and device work skipped after speech gate failure.|
|E17|Timing and rate work skipped for the same reason.|
|E18|Pitch and spectral intervention work skipped for the same reason.|
|E19|No semantic confusability map without ambiguity judgments.|
|E20|Only feasibility reference and evaluation speakers separated. No transfer study.|
|E21|No physical replay authorization or facilities used.|
|E22|No listeners recruited or blinded study conducted.|
|E23|Structured total taxonomy and competing field values screened. No independent financial adjudication.|
|E24|124 raw lossy probes. None counted as verified discoveries.|
|E25|248 intact placements with explicit cross-wave deduplication.|
|E26|248 paired synthetic distractors, excluded from verified yield.|
|E27|55/93 shared amount strings across fields. No basis to equate repeated digits with ambiguous intent.|
|E28|Arithmetic disagreements retained, unresolved records counted.|
|E29|Layout-group screen only. True held-out merchant transfer unavailable.|
|E30|OCR and privileged annotated-line parser comparison. End-to-end and causal decomposition unavailable.|

## Assessment of all competing hypotheses

The [original hypotheses](../../proposals/044/hypotheses.csv) remain unchanged. These dispositions concern the evidence available in this block.

|ID|Evidence assessment|
|---|---|
|H01|Unsupported. No physically validated query advantage.|
|H02|Unresolved. No perceptual labels to test misalignment.|
|H03|No digital nomination gain. Human review efficiency unmeasured.|
|H04|Untested against gradients or confidence. No exclusive source coverage in the shared comparison.|
|H05|Unresolved. Deduplication mattered for denominators, but there was no pre-deduplication advantage estimate.|
|H06|No observed shortest-policy deficit in affected sources. Mechanism diversity remains unknown.|
|H07|Intact padding was realizable digitally. Physical impossibility untested.|
|H08|Unknown because listener ambiguity was unmeasured.|
|H09|Unknown without over-the-air replication.|
|H10|Different acoustic responses observed. Architecture-specific neural vulnerability untested.|
|H11|Field-selection errors plausible, especially with Vision. OCR versus semantic causation unresolved.|
|H12|Arithmetic is fallible on these labels. Precision improvement untested.|
|H13|Unknown without true merchant and template transfer.|
|H14|Digital validity and operational evidence were separable. Statistical independence untested.|
|H15|No cross-environment robustness conclusion.|
|H16|No general existence or impossibility analysis authorized.|
|H17|Simple controls matched source yield. Human and computation parity in a broader task remains untested.|
|H18|Large clean-quality differences and selection effects complicate comparisons. No isolation of architecture or parent difficulty.|
|H19|Substantial missing adjudication capacity. No estimate of independent reader disagreement.|
|H20|A useful negative boundary emerged. With guaranteed pixel transport and known hit masks, a single valid nomination cannot distinguish ranking rules on source yield.|

## Decision

Do not advance to E31–E40. A different validation question would need an independent semantic authority, stronger extraction quality and measurable room for policies to disagree. A future owner decision could choose between an operational search comparison and a narrower certification question. The present data support a finite minimality check and a concrete layout sensitivity finding. They do not support a general discovery advantage, practical harm estimate or repair recommendation.
