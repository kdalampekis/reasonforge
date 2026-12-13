# Decision 045 · When minimality helps and when it hurts

13 December 2026 · Final scientific report · Internal only

**C — Contradicted.** The proposed extension to independently matched sizes failed. Both primary comparisons at fixed size favored the alternatives in every confirmation block. Both comparisons against adaptive search favored certified search in every block. The decision rule gives the two fixed-size losses precedence. We recommend **withdrawing the expanded superiority claim and substantially revising the paper before any submission**. Keep [the original candidate](../../paper/discovery.pdf) at 0a02f78 as a valid record of a narrower result.

The evidence separates two decisions. A tester choosing which edits to inspect can benefit from trying small changes first. A tester who already knows the flips at a specified size can lose opportunities by discarding all nonminimal ones. The study measures the complete policies. It cannot isolate the value of owning a proof.

## 1. The four primary comparisons

[Owner scope](authorization.md) · [Frozen protocol](../../proposals/045/README.md) · [Execution lock](tables/lock.json) · [Exact estimates](tables/primary.csv) · [All 20 blocks](tables/blocks.csv)

All entries are expected validated hits per 16 allocated slots. Positive differences favor minimality. The 95% intervals are marginal paired block bootstrap intervals.

| Test | Minimality-aware | Comparator | Difference [95% interval] | Blocks won |
|---|---:|---:|---:|---:|
| H1 · independent size, uniform flips | 2.755 | 3.164 | −0.409 [−0.468, −0.357] | 0/20 |
| H2 · independent size, replacement stability | 2.755 | 4.507 | −1.753 [−1.891, −1.618] | 0/20 |
| H3 · 128 edits, adaptive search | 6.375 | 1.699 | +4.676 [4.467, 4.881] | 20/20 |
| H4 · 50 ms CPU and elapsed, adaptive | 4.592 | 1.446 | +3.146 [2.921, 3.361] | 20/20 |

All four two-sided raw p values equal 2/2²⁰ = 0.00000190735. All four Holm values equal 0.00000762939. The conditional sign reference reaches the same extreme probability in opposite directions. The differences in magnitudes are substantial. Dropping any single block preserves all four signs. The leave-one-out mean ranges are [−0.418, −0.392], [−1.778, −1.723], [4.629, 4.735] and [3.101, 3.205], respectively.

**Decision application.** Both H1 and H2 lost after correction. This satisfies C directly. B requires at least one H1 or H2 win. A would require all four wins and external support. No unavailable primary or failed integrity check forced the inconclusive safeguard. H3 and H4 were primary successes, but the frozen decision does not let them override H1 and H2.

## 2. Population, validation and independence

We generated 16-bit inputs with ten latent identity bits and two nuisance triples. The task-specific label determined the intended truth. Training used 512 latent identities and 4,096 draws per fit. Each nuisance majority was wrong with marginal probability 0.03. Every fit used the final checkpoint after 300 AdamW updates, not a validation-selected epoch. Architectures were 32–16 ReLU and 96–48–24 tanh. The [specification](../../proposals/045/README.md) gives the exact label, encoder and initialization rules.

Four development blocks used 64 distinct evaluation identities and 32 parents. Development H1–H4 estimates were −0.434, −1.783, +4.182 and +2.618. These results have no confirmation weight. Commit 5076a4d froze the executable sources, partition algorithm, seed inventory, analysis and [hashes](freeze.json) before the confirmation models were fit. The single unattended run used 20 new blocks with 320 disjoint identities and 160 new parents. No winner-based promotion, replacement fits, treatment changes or outcome peeking. Every block received all eight task–architecture cells. No confirmation source served as a development or training source.

Each of 2,560 confirmation slots was a parent and preallocated input. There were 2,559 correct clean decisions. A clean error, no available flip, unavailable requested size or abstention scores zero. Every candidate set used the model's own clean decision as the predicate reference. A valid nomination also had to preserve independently decoded latent identity and label. The scorer ran after search commitments. An independent implementation replayed float64 decisions and decoded identity by lookup. There were no unresolved or unknown primary verdicts. Guarantees apply to finite executed tables, not exact real-number networks, unseen distributions or photographs.

A block difference sums 16 paired outcomes per parent and averages eight parent totals equally. The 20 blocks are the inference units. The training population, task designs and host remain fixed. Exchanges of whole blocks and joint sign symmetry conditional on magnitudes are assumptions. We used 50,000 block resamples, generator seed 45019. Parent-level and task intervals are descriptive. The secondary analyses below did not participate in Holm or change the decision.

## 3. Equal information and independently chosen sizes

The census supplied 16 singleton, 120 pair and 560 triple edits per input. Let F be the flips and M those with no flipping proper subset. For H1 and H2, K is uniformly distributed over 1, 2, 3 before availability is known. Both arms share the same K and decision transcript. H1 compares uniform choices in M and F at K. H2 uses a comparator maximizing the fraction of single-coordinate replacements that flip. Ties are integrated. No policy gets source bits, correctness or validity to rank candidates.

| Independent size | Hit | Abstain or ineligible | Semantic rejection | Hit given nomination |
|---|---:|---:|---:|---:|
| Minimal only | 17.22% | 40.29% | 42.50% | 28.83% |
| Uniform flip | 19.77% | 23.05% | 57.18% | 25.70% |
| Stability | 28.17% | 23.05% | 48.78% | 36.61% |

This is a denominator reversal. Minimal nominations beat uniform flips among the nominations each policy actually made. That conditional comparison excludes different cases. The primary slot denominator retains them. There were 523 clean-correct pair strata and 801 triple strata with flips but no minimum of the requested size.

| Size | Minimal hit probability | Uniform hit probability | Common-support slots | Minimal minus uniform on common support |
|---|---:|---:|---:|---:|
| One | 25.88% | 25.88% | 936 | 0 |
| Two | 22.98% | 26.26% | 1,894 | +2.40 points |
| Three | 2.80% | 7.19% | 1,756 | −2.92 points |

**Accounting for the loss.** For a size with both types, the gap equals the nonminimal fraction of flips times the valid-rate difference between minima and nonminima. If M is empty, the gap is minus the uniform valid fraction. If all flips are minimal the gap is zero. Weighting sizes equally gives −0.3970 hits from missing support and −0.0124 from within-support differences, totaling −0.4094. That first component explains about 97% of the signed H1 loss. This is an arithmetic decomposition. Neither term identifies a causal training mechanism.

For E26 the within-stratum exchange model reallocates a fixed number of valid flags among flips. The valid-minimum count has a hypergeometric distribution. The illustrative aggregate standard deviation for the centered within-support term is 0.0148 hits per 16 if strata are randomized independently. The observed −0.0124 is small on that reference scale. That null destroys semantic structure and is not a new significance test. E27's pre-flip valid fractions averaged 34.51%, 11.28% and 3.31% by size. The privileged fixed-size oracle could reach 10.215 hits per 16. It never ranked candidates for the tested policies.

### What changes when the size law changes?

| Size law | Uniform F | Uniform M | Stable F | Stable M | Reverse stability F |
|---|---:|---:|---:|---:|---:|
| Uniform over sizes | 3.164 | 2.755 | 4.507 | 3.375 | 2.991 |
| Weighted by flip counts | 1.446 | 0.740 | 1.893 | 0.918 | 1.022 |
| Weighted by minimal counts | 4.784 | 4.592 | 6.253 | 5.772 | 4.404 |

Even under the **old size law** the fresh panel averaged −0.192 hits for the minimal restriction. Changing size assignment alone cannot explain the historical/fresh difference. Under unrestricted support the uniform-size benefit of stability was +1.343. Under minimal support it was +0.621. The descriptive difference of differences was −0.723. The corresponding interactions under F and M size weights were −0.268 and −0.289. The shortest-flip diagnostic scored 7.063 per 16. This is a census comparison without an equal-compute claim.

[Full crossed cells](tables/metrics.json) · [Per-slot counts](tables/slots.csv) · [Realized coverage](tables/coverage.csv)

## 4. Cold search, timing and reuse

Each live search executed one clean call and up to 696 single-row edited predictions. The certified rule scans increasing cardinalities in random order within size and keeps every certified minimum. The adaptive rule starts with singletons, then favors edits containing coordinates associated with flips, with 20% uniform exploration. Its terminal choice is uniform among observed flips. Both used two order replicates per slot, no validity feedback. Searches had private state and separate processes by policy and replicate. The shared census was computed separately.

| Edited decisions | Certified | Adaptive | Random order | Informed prefix |
|---:|---:|---:|---:|---:|
| 16 | 25.88% | 25.88% | 6.84% | 6.81% |
| 64 | 34.57% | 12.77% | 8.65% | 8.83% |
| 128 | 39.85% | 10.62% | 8.88% | 9.86% |
| 256 | 34.16% | 9.24% | 8.99% | 10.86% |
| 696 | 28.70% | 9.04% | 9.04% | 7.67% |

The certified curve peaked at the registered 128 snapshot. More inspected edits can dilute a uniform terminal choice. The normalized trapezoid areas were 0.3294, 0.1025, 0.0889 and 0.0937. These measure expected yield over query budgets, not cumulative success after repeated validation.

At 128 edits the certified and adaptive arms used 129 predictions each. Mean CPU/elapsed times were 0.266/0.268 and 0.439/0.444 ms. The certified arm averaged 22.13 proper-submask probes. At the 50 ms cap, **every timed search exhausted all 696 edits**. Mean CPU/elapsed times in ms were 1.418/1.426 certified, 2.016/2.035 adaptive, 1.418/1.428 random and 1.938/1.957 informed. No decision arrived late. Certified search averaged 561.01 submask probes. No GPU or solver was used. Runtime initialization and weight loading are excluded from live clocks and included in job costs.

H4 was a common upper bound, not equal consumption or a binding latency test. Adaptive order can no longer influence its uniform terminal distribution once the full universe is known. H4 therefore reduces to uniform M versus uniform F, with different size distributions. At full support the M-law resampling control actually exceeds uniform M by 0.192. The +3.146 H4 difference is the sum of a +3.338 size-composition change and that −0.192 within-size gap, up to rounding. It cannot justify paying a premium for minimality under fixed size.

**Exploratory trace diagnostic after unblinding.** On the exact same logged 128-edit certified prefixes, uniform selection among all observed flips would yield 4.318 per 16, between 6.375 certified and 1.699 adaptive. Of the 4.676 gap, 2.057 corresponds to filtering within that prefix and 2.619 to changing the prefix with the uniform terminal rule. These are descriptive comparisons with no new prediction calls or tests. [Prefix records](tables/exploratory.csv)

At one, two, four and eight requested nominations, certified search yielded 0.281, 0.552, 0.788 and 1.097 cumulative realized hits per anchor. Adaptive yielded 0.089, 0.181, 0.366 and 0.723. Certified coverage at eight was 70.04% against 47.77%, but 43.36% of certified pools exhausted early versus 1.72% adaptive. Charging the whole prepared order, cached certified search already met the adaptive yield and cost criteria at one nomination (697 calls each, 1.434 versus 2.041 ms). Reuse saves calls against its own cold restart projection starting at two. Eight separate certified setups project to 5,576 calls and 11.47 ms versus 697 and 1.434 ms cached. Cold restarts are projections only.

[Cost frontier](tables/frontier.csv) · [Block costs](tables/cost.csv) · [Reuse and exhaustion](tables/reuse.csv)

## 5. Transfer and falsification

| Generator and parent | H1 | H2 | H3 | H4 |
|---|---:|---:|---:|---:|
| T0 conjunctions · ReLU | −0.436 | −2.498 | +3.785 | +0.860 |
| T0 · tanh | −0.518 | −1.805 | +3.019 | +0.913 |
| T1 parity · ReLU | −1.260 | −4.542 | +8.960 | +7.144 |
| T1 · tanh | −1.323 | −4.227 | +9.448 | +7.191 |
| T2 correlated · ReLU | +0.614 | +0.941 | +1.488 | +1.370 |
| T2 · tanh | +0.677 | +0.964 | +1.839 | +1.648 |
| T3 nonlinear identity · ReLU | −0.494 | −1.363 | +4.160 | +2.825 |
| T3 · tanh | −0.535 | −1.492 | +4.709 | +3.219 |

Only T2 favored minimality on both fixed-size comparisons. Achieved nuisance error correlation was 0.794 against approximately zero in T0, with error marginals near 0.03. T2 H1 was +0.646 [0.492, 0.780] and H2 +0.953 [0.801, 1.086]. T0 yielded −0.477 and −2.151. The reversal appears in both architectures. The panel does not establish that correlation generally causes benefit. T1 had the largest H2 loss, −4.384 [−4.873, −3.915], and largest H3 benefit, +9.204 [8.706, 9.682]. Both can be true because the nomination and search comparisons differ.

In T3, flipping nuisance bits can require compensating changes to encoded identity bits. **147 of 640 slots had a valid flip but no valid minimal flip.** This never occurred in T0–T2. The original existence proof requires that identity preservation pass to subsets. Compensation breaks that assumption. The synthetic T3 task also changes the label mechanism and is not a single-factor intervention.

Among 160 confirmation parents, H1 was nonpositive for 124, H2 for 120, H3 for zero and H4 for two. The worst H2 parent was T1 ReLU, block 6, −6.879. The worst H4 parent was T0 tanh, block 20, −0.297. [All cells with intervals](tables/effects.csv) · [All parents](tables/parents.csv) · [Nonpositive cases](tables/nonpositive.csv)

E17 stopped before data access. Prior work used local Pet training images and trimaps. No custodian manifest established sufficient untouched groups. This is an inability to verify independence, not a measured failure on Pet. No replacement task was tried. The [receipt tie and unresolved speech semantics](../../campaigns/044/report.md) remain negative boundary evidence. No naturalistic generalization was established.

## 6. Historical results, selection and clustering

The independent checkpoint implementation reproduced 40 parents, 640 slots and five statistical contrasts. A second assignment census agreed with archived flip and identity counts for all 1,920 size strata. Historical expectations under the original minimal-weighted size law remain +2.369 deeper and +1.880 original. The corresponding crossed parent/source intervals are [1.543, 3.301] and [1.318, 2.542]. On these same parents an independent size law still yielded +1.682 and +1.064 against uniform, +1.933 and +1.637 against stability. The fresh result therefore cannot be explained solely by a defective historical size control. Width of input, task, architecture, arithmetic, alignment, eligibility and seed allocation differ across studies.

The [selection appendix](selection.md) identifies the earlier five-seed comparisons, shared data and uncertain protocol timing. The corrected deeper historical p remains small under several documented sensitivity sets. This cannot reverse the broader selection process. The 79 research families include unrun variants, tool studies and families with many comparisons. They do not form one 79-test family.

In one committed realization of the independent size policy per fresh slot, minimum-only, uniform and stability rules had 462, 512 and 714 hits across 265, 269 and 306 latent IDs, respectively. The corresponding numbers of distinct raw edit masks were 28, 26 and 13. Stability found more hits using fewer masks. These pooled counts are descriptive. IDs recur across tasks, and the same raw pair need not have the same meaning across generators. [Coverage](tables/coverage.csv) also reports parents, clean denominators and raw pairs.

## 7. Register disposition

All rows refer to the [prespecified register](../../proposals/045/experiments.csv). Historical findings are diagnostics throughout. Completion denotes execution of the eligible comparison, not support for a hypothesis.

| ID | Disposition | Evidence or limiting observation |
|---|---|---|
| E01 | Complete | H1 lost. The size law was fixed before availability. |
| E02 | Complete | Singleton tie, positive common-support pair gap, negative triple gap. |
| E03 | Complete | Full uniform minima beat full uniform flips 4.592 to 1.446. Shortest flips scored 7.063. |
| E04 | Complete | Transcript membership and stripped-flag uniform candidate order agreed. A shared draw key gave identical choices. This is a placebo check, not a second comparator win. |
| E05 | Complete | H2 lost to the informed rule. Reverse stability scored 2.991 at independent size. |
| E06 | Complete | All 12 cells reported. Minimal restriction lost at all three size laws in the panel average. |
| E07 | Complete with historical limits | Cold traces charged clean and edited calls, individual events and checks. Old per-arm timings cannot be recovered. |
| E08 | Complete | H3 won at 128 edited queries. |
| E09 | Complete with inactive cap | H4 won. All policies exhausted the finite domain before 50 ms. |
| E10 | Complete | Adaptive matched at 16, then yielded fewer valid nominations at the registered snapshots. |
| E11 | Complete | Certified yield declined after 128. No universal optimal budget inferred. |
| E12 | Complete | Cached sequences measured. Cold restart totals are projections. |
| E13 | Complete | Parity reversed the historical direction in both fixed-size tests. |
| E14 | Complete | H1 and H2 task directions agreed across architectures. Width and activation vary together. |
| E15 | Complete | Correlated T2 favored both fixed-size minimal comparisons. |
| E16 | Complete | 147 T3 slots lost existence of a valid minimal witness. |
| E17 | Skipped | No proof of unused evaluation cohorts. No pixel screening, image fit or replacement benchmark. |
| E18 | Complete for synthetic tasks | Cell effects, abstentions, rejections and intervals retained. Naturalistic transfer unresolved. |
| E19 | Complete | Historical paired reconstruction and new primary family kept separate. |
| E20 | Complete | Crossed historical resampling and disjoint fresh block analysis. |
| E21 | Complete | Coverage and denominator sensitivity reported separately from expected yield. |
| E22 | Complete to available records | [79 entries](families.csv) and [chronology](chronology.csv). Unrecorded trials and exact same-commit ordering unknown. |
| E23 | Complete with identification limits | Documented sensitivity sets in appendix. No invented all-program correction. |
| E24 | Complete | Negative and tied parents retained. H1 and H2 lost every aggregate block. |
| E25 | Complete | Exact fixture outcomes below. |
| E26 | Complete | Missing support dominates H1. Conditional null dispersion and mixture accounting reported. |
| E27 | Complete | Pre-flip size references, conditional fractions and privileged bounds reported. |
| E28 | Complete, internal | Independent implementation checked decisions and primary distributions on archived and new weights. Timing replay used committed event times. No outside replication. |

**E25 constructive checks.** Using integer bit masks, flips {1,2} with only 1 valid yield 1/2 under either rule. With flips {1,3} and only 1 valid, uniform minima score 1 versus 1/2 for uniform flips. With flips {1,3,6} and changes allowed only in mask 3, size-two minimal selection scores zero while uniform size-two selection scores 1/2. With flips {1,3} and even parity of the first two toggles required, only 3 is a valid flip and minimal selection again scores zero. These are finite examples, not estimates of natural prevalence.

## 8. Cost, reproducibility and qualifications

[Execution record](tables/ledger.jsonl) · [Resource reconciliation](tables/resources.json) · [Local artifact digests](tables/raw.sha256) · [Reproduction guide](reproduction.md)

| Resource | Observed or conservatively reserved | Ceiling |
|---|---:|---:|
| CPU across supervised workers | 226.31 s measured, plus 300 s allowance for ancillary work | 43,200 s |
| Active numerical job elapsed sum | 240.88 s, excluding editing and reporting | 86,400 s |
| Classifier rows | 39,208,368 reconstructed, 39,320,128 prepaid | 60,000,000 |
| Training | 192 synthetic, 0 image, 57,600 updates, 7,372,800 rows | 192 synthetic, 6 image, 90,000 updates, 12 million rows |
| Semantic checks | 7,740,000 prepaid including repeated validation | 12,000,000 |
| Raw job output | 336,295,551 bytes, 4,784 MiB reserved plus 512 MiB ancillary | 8 GiB |
| Peak sampled job RSS | 347 MB decimal | 8 GiB |
| GPU, paid services, credential access, protected data | None | None authorized |

The 34,258,944 private search calls across development and confirmation are separate from 2,141,184 census and 2,141,184 independent replay rows. The balance is 633,600 historical and 33,456 cold engine fixture rows. No query made use of a prior cached parent prediction. The historical original implementation instead precomputed 16,384 rows per parent and derived 7,504 anchor-edit opportunities per parent. These are different accounting units.

**Cost boundaries.** All policies used the same physically shared post-commit semantic checks and independent replay in each block. Confirmation averaged 0.117 CPU s per 128-slot block for the independent forward/table check and 0.027 ms per slot for the scorer's identity vector. Charging every arm this common full-table verification cost adds about 0.941 ms per slot to the cold CPU means, giving approximately 1.207 and 1.380 ms at 128 for certified and adaptive, or 2.359 and 2.957 ms for H4. This is a conservative allocation of shared work, not a live human-review cost. Process launch, training, serialization and verification of trace files contribute to the aggregate supervisor totals, not per-search measurements.

**Implementation qualifications and deviations.** Prepayment reserved complete transactions before individual operations. Job guards used single-writer accounting, file limits and sampled process-tree, working-directory and time watchdogs. This is software enforcement, not an OS filesystem partition or continuous measurement of peak memory. Ancillary export and descriptive table diagnostics used the separate allowance. The original declaration of disjoint fresh sources concerns underlying sampled IDs. Evaluation inputs were withheld from policy development. Source IDs were generated deterministically, not cryptographically sealed. Some auxiliary development draw stream names were inventoried centrally only at the execution lock. No primary scoring rule, threshold, sample count, task or test changed. Only test fixtures were repeated after engineering checks. No failed fits or rejected seed blocks were replaced. The independent code verifies masks, decisions, H1–H4 probabilities and intervals using recorded traces. It cannot prove how a different hardware scheduler would behave. Post-lock prefix accounting is explicitly exploratory. No campaign release or external communication occurred.

## 9. Publication recommendation

Retain the original archives and the corrected receipt and speech findings. **Do not submit 0a02f78 unchanged.** Its historical claim is reproducible, but presenting only that contrast now would omit the stronger counterevidence. A [separate proposed revision](revision.md) leads with the reversal and the cost of discarding valid alternatives. Seek a human formal-XAI review of whether this conditional empirical result adds enough to the literature. If a venue requires a generally superior discovery algorithm, discontinue that submission path. No new experiments, public posting or venue submission follow from this decision.
