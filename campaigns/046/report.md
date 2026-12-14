# What survives minimal filtering?

**ReasonForge · Decision 046 · Final scientific assessment · 13 December 2026**

**Disposition 4 — Limits characterized. Discontinue the superiority submission.** No fresh confirmation, revised manuscript or external claim is warranted. The strongest finding concerns how a choice of predicate and ranking changes the witnesses available to a verifier.

At the locked point, unfiltered stability produced more valid nominations than certified filtering followed by the same stability ranking in every development block. Keeping all flips also lets the ranker use their subset relationships. Removing candidates improved uniform sampling but gave up that advantage once the comparator used neighborhood information.

| Blind nomination policy | Expected hits / 16 | CM-S gain | Positive blocks | Gate |
|---|---:|---:|---:|---|
| CM-S · certified + stability | 7.504 | — | — | Candidate |
| CA-S · all + stability | 7.734 | −0.230 | 0/4 | Fail |
| CM-U · certified + uniform | 5.893 | +1.611 | 4/4 | Pass |
| AD-S · adaptive + stability | 5.210 | +2.294 | 4/4 | Pass |
| CA-D · all + subset density | 5.893 | +1.611 | 4/4 | Pass |

Each gain had to reach **+0.25** with **at least three** positive blocks. Only three contrasts passed. No favorable size, time, subgroup or semantic regime can substitute. Phase C was skipped before creating any new identities or models. The four blocks supply descriptive estimates only.

**Why disposition 4?** Corrected replay passed. Confirmation support is unavailable. The yield winner took slightly longer in two blocks, so the stricter all-block cost dominance rule also failed. This small timing distinction gives no evidence that filtering is faster. Neither disposition 2 nor 3 applies.

**Scope.** The trained models are real, the tasks synthetic. This assessment leaves Decision 045's adverse disposition C intact. Discovery, semantic validity, certification, physical applicability and downstream improvement impose different evidence requirements. No neural repair was tested.

## 1 · What a certificate guarantees

Fix a correctly classified binary input x and deterministic classifier f. D consists of nonempty XOR masks of size at most three. Let F contain masks changing f(x), and V those preserving both decoded source ID and task truth. The clean empty mask is a separate nonflipping control. Min removes any member having a strictly smaller member under set inclusion. Minimum cardinality would also remove larger incomparable minima.

**A = Min(F) ∩ V. B = Min(F ∩ V).** For a semantically valid minimal counterexample, use B. To certify A every proper subset must fail to flip. To certify B every proper subset must either fail to flip or independently fail validity. A certificate for one mask asserts nothing about the enumeration of other masks.

**Proof.** Every A member is valid and lacks any smaller flip, so belongs to B. From any valid flip finite descent reaches B. A exists exactly when some valid flip lacks a smaller flip. Members of B outside A are precisely the valid flips having a smaller flip but no smaller valid flip. Thus equality for fixed F,V holds iff every valid flip with a smaller flip has a smaller valid flip.

Downward closure of V in D guarantees equality for every F. Conversely given a lower invalid mask under a valid one, choose F to contain exactly those two. Only the larger survives in B and A is empty. Necessity quantifies over arbitrary flip families. A restricted network class need not realize that pair. No classifier monotonicity is needed.

Restricting to a lower set before or after minimization gives the same result because every lower witness survives. At exactly k every distinct pair is incomparable. Minimizing within that layer returns all eligible masks. Requiring global minimality first and then exactly k can return none. For F = {1,3} in integer mask notation, only 1 survives globally. At size two, 3 survives within the layer.

**Exhaustive check.** Two implementations agreed on all 128 × 128 three-bit families. Equality held in 12,379, strict inclusion with both nonempty in 1,296 and total loss in 2,709. Exactly 19 validity families gave equality for every F. With V = {3}, F = {3} gives equality, F = {1,3} loses everything. Adding 4 to both in the latter case preserves existence but loses 3. These counts describe truth tables, without a model prevalence interpretation.

## 2 · Compensation and the boundary of validity

T0–T2 preserve the low ten bits by leaving them intact. T3 decodes raw bit 8 by XOR with the AND of bits 10 and 11, and bit 9 by XOR with the AND of bits 12 and 13. Dropping one edit can destroy compensation. A correct label alone allows unrelated sources. Even exact ID preservation supplies no test of physical plausibility.

**Archived certificate.** The already inspected T3 input 27761 decodes to 369. Raw pair {12,15} flips the classifier but changes ID to 881. Either adding bit 13 or adding bit 9 restores identity. Both triples flip. Their only flipping proper subset is the invalid pair. All seven prediction minima are invalid. The archived margins and a separate subset check establish this illustration without querying a confirmation model. The [subset record](tables/formal.json) includes all eight entries per triple.

**Development census, upper bound three.** Each task has 128 assigned slots. Counts of masks sum over slots. Strict includes total loss.

| Task | Valid edits | Valid flips | A masks | B masks | Slots with B | Strict | Total loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| T0 | 5,248 | 1,089 | 178 | 178 | 118 | 0 | 0 |
| T1 | 5,248 | 1,962 | 286 | 286 | 128 | 0 | 0 |
| T2 | 5,248 | 559 | 102 | 102 | 57 | 0 | 0 |
| T3 | 3,460 | 710 | 122 | 248 | 128 | 75 | 41 |

T3 had 34 additional slots with partial loss. At **exactly three after global filtering**, 127 slots offered valid triples, 6 offered an A triple and 67 offered a B triple. Minimizing only inside the triple layer would retain all 484 valid flips there. The existence guarantee for an upper bound does not extend to this output restriction.

The separate 045 record gives 147 total losses in 640 T3 slots. It cannot supply the strict-inclusion count. Neither that selected illustration nor the development census is fresh external evidence.

## 3 · What was held fixed

Only the four hash-checked 045 development blocks entered search. Each pairs 16 source identities across T0–T3 and two architectures, giving 64 distinct identities, 32 parents and 512 assigned slots. All clean decisions were correct. T0 is a disjunction of two bit conjunctions, T1 a parity rule, T2 changes nuisance error dependence and T3 uses compensated encoding. ReLU parents have hidden widths 32,16 and tanh parents 96,48,24. Depth, width and activation move together.

Each replicate sees a clean call and a scheduled prefix of 16 singleton, 120 pair and 560 triple masks. C shuffles within size in increasing size order, R shuffles globally. AD starts with shuffled singletons, then explores uniformly with probability 0.2 or maximizes mean smoothed coordinate flip frequency with uniform ties. Masks are distinct within a trace. Two replicates reuse the same parent and source.

**Blind ranking.** Search receives opaque coordinates and responses. A in policy codes means all observed flips. M admits flips only after all lower responses are present and nonflipping. An observed lower flip refutes a candidate even if other evidence is missing. Missing evidence alone gives UNKNOWN. Neither status is a positive certificate. S maximizes the fraction of observed one-coordinate replacements of the same size that flip. D minimizes the observed proper-subset flip fraction. Both use zero when no neighbors of the relevant kind were seen and use the full transcript before filtering. U samples uniformly, L chooses shortest. Uniform terminal ties are integrated.

**Estimand.** Sum expected valid nominations over 16 slots, average replicates within slot, then parents within block and blocks equally. Invalid, unavailable, late-only, unknown and clean-error slots earn zero. Every policy reserves one final validation. The offline evaluator computes tie expectations separately. It never returns them to search. Equal prefix access permits different uses of subset information and different computation.

All combinations of six checkpoints, two output rules, three k values, three orders, both supports and four ranks appear in the [panel](tables/panel.csv). Reduced generation clips duplicate endpoints, filters nonadaptive orders and regenerates AD. [Contrasts](tables/contrasts.csv) include all reversals. There is no separate generator effect estimate because every method starts from the same combinatorial rule.

## 4 · Where the advantage changes sign

At 128 edits with outputs of at most two, C exposed no triples. Both C supports offered a nomination on 967/1,024 slot-replicates and contained a valid candidate on 741. Filtering removed 7,475 of 11,858 flips and reduced valid flips from 2,824 to 1,199. Conditional expected success among offered nominations was 49.7% for CM-S and 51.2% for CA-S. The corresponding realized successes were 476 and 493.

| Order | All U | Minimal U | All S | Minimal S | All D | Shortest all |
|---|---:|---:|---:|---:|---:|---:|
| C | 4.122 | 5.893 | 7.734 | 7.504 | 5.893 | 6.614 |
| AD | 4.247 | 5.953 | 5.210 | 5.947 | 5.953 | 6.665 |
| R | 2.649 | 1.112 | 2.796 | 1.112 | 2.807 | 3.210 |

**Filtering × ranking.** The C filtering increment goes from +1.771 under U to −0.230 under S, an interaction of −2.001. Stability adds 3.612 without filtering and 1.611 after it. D reproduces CM-U here because all singletons have been queried and a nonempty flip pool has a zero-density member. D has no general certification guarantee. Under R, 2,034 flips were unresolved and 266 refuted, leaving just 148 verified minima across 134 opportunities.

**Allocation matters.** At S, filtering adds 0.737 with AD and subtracts 1.684 with R. Relative to C the interactions are +0.967 and −1.454. AD spent 79,477/131,072 edits on ineligible triples and R spent 105,641. Regenerating AD at radius two raised AD-S to 8.140, above CA-S. This comparison changes its history and opportunities. It cannot replace the gate.

At exactly two, CM-S scored 5.254 against 7.734 for CA-S. At one all C policies tied at 4.016. At exactly three C abstained throughout the 128 prefix. No backfilling was allowed. At 64 edits CM-S beat CA-S 4.969 to 3.717 under the upper bound two. At 136 it lost 7.797 to 8.216.

## 5 · The strongest counterexamples

**Same prefix, opposite verdicts.** Block 1, T0 ReLU slot 1, replicate 1 has prefix digest beginning d43dff56. Both rankings have unique winners. CM-S chooses model mask 49152. Neither singleton 16384 nor 32768 flips, so this is a correct prediction certificate. The nominee fails identity. CA-S chooses mask index 126 and succeeds. Proof replay cannot change either verdict.

| Task | ReLU CM-S | ReLU CA-S | Tanh CM-S | Tanh CA-S |
|---|---:|---:|---:|---:|
| T0 | 10.167 | 12.625 | 6.583 | 8.688 |
| T1 | 13.104 | 14.438 | 11.229 | 13.833 |
| T2 | 2.542 | 0.125 | 3.563 | 0.063 |
| T3 | 6.306 | 5.792 | 6.542 | 6.313 |

The largest reversal favoring filtering occurs on T2 tanh. That previously noticed task cannot establish an independently selected subgroup claim. Across replicates the paired expectation favored filtering 102 times, opposed it 91 times and tied 831 times. Larger adverse differences explain the negative mean despite more positive cases. Those observations are clustered.

**Coverage versus one draw.** For a nested certified pool with N candidates and G valid, adding n candidates including g valid ones lowers the uniform yield iff gN < Gn for N positive. No additions leave yield unchanged. There was no support loss on nested traces. The top-ranked set itself need not be nested.

| C, outputs ≤3 | Valid opportunity / 1,024 | Uniform M hits / 16 | Diluted since preceding snapshot | No addition |
|---|---:|---:|---:|---:|
| 128 | 741 | 5.893 | 206 | 335 |
| 136 | 762 | 5.955 | 93 | 821 |
| 256 | 768 | 4.898 | 315 | 519 |
| 696 | 780 | 3.974 | 471 | 310 |

The 045 archived prefixes independently reconcile this arithmetic. Between 128 and 696, coverage rose from 3,775 to 4,062 of 5,120 traces while uniform yield fell from 39.85% to 28.70%. Coverage is an evaluator diagnostic. A blind agent receives no intermediate validity feedback.

## 6 · Semantic information has a price

The known-validity census costs 696 edited checks per slot plus the clean control. With complete validity access every eligible choice succeeds by construction. B and all valid flips offer the same upper-bound opportunities by descent. The [known table](tables/known.csv) separates support and availability from ranking ties. There is no efficiency claim from that identity.

**Metered experiment.** Each run starts with all 697 decisions. Within a rank and size rule, policies share a seeded candidate order. A checks flips until one passes, P first discards prediction nonminima, and B must additionally exclude every proper flipping subset of any valid proposal, even outside its output size. Only a reached candidate can be nominated. Within-run caches avoid duplicate calls. At exhaustion a cached proof may suffice. The table counts first successes out of 1,024 assignments for outputs ≤3. Remaining assignments abstain.

| Rank | Policy | 1 check | 4 checks | 16 checks | Calls used at 16 |
|---|---|---:|---:|---:|---:|
| Uniform | A | 84 | 285 | 659 | 9,761 |
| Uniform | P | 251 | 493 | 760 | 6,077 |
| Uniform | B | 13 | 241 | 648 | 13,721 |
| Stability | A | 68 | 271 | 702 | 9,151 |
| Stability | P | 247 | 434 | 731 | 6,914 |
| Stability | B | 2 | 194 | 696 | 15,489 |
| Density | A | 236 | 528 | 811 | 6,697 |
| Density | P | 236 | 523 | 769 | 5,881 |
| Density | B | 236 | 528 | 811 | 6,697 |

With stability at 16, B used 768 fresh subset calls and encountered 12,894 invalid calls overall. A used 8,449 invalid calls. Density gave A and B identical totals here, although their proof requirements differ. These descriptive outcomes preclude a universal ordering by cost or yield. The [metered tables](tables/meter.csv) retain every domain, cap, rank, task and policy. These are repeated looks at one panel and cannot be compared as equal-information wins against blind search.

## 7 · Private execution and matched limits

Native single-thread searches used loaded weights and initialized random streams. The clock covers clean inference, mask construction, order, edited inference, admissibility and maintaining a nomination-ready tie pool. The transcript and lower responses supply the proof. Readout, independent serialization, replay and validation follow separately. No batch prediction or cached classifier table served the search.

| Arm | Fixed CPU / wall µs | 50 µs hits | 200 µs hits | 500 µs hits | Rows at 200 |
|---|---:|---:|---:|---:|---:|
| CM-S | 290 / 296 | 4.312 | 6.559 | 7.647 | 138.33 |
| CA-S | 291 / 296 | 3.534 | 5.939 | 7.978 | 138.17 |
| CM-U | 264 / 270 | 4.366 | 5.639 | 5.945 | 152.69 |
| AD-S | 442 / 448 | 3.608 | 4.078 | 5.258 | 68.67 |
| CA-D | 265 / 268 | 4.322 | 5.663 | 5.914 | 152.57 |

Fixed means include 129 calls. Live means include clean and late attempts. On either clock exceeding the cap only the preceding completed state counts. The 15,061 late calls remain charged. Every arm at each deadline committed an edit on at least 98.7% of assignments and hit the deadline before exhaustion on at least 87.0%. Timer-pair median was 1 µs over 10,000 pairs per block. All pass the numerical informativeness rules. A single worker ran, but OS interference cannot be excluded. At 200 µs the largest overshoot was 1,318 µs. The change in ordering across deadlines and scheduler jitter preclude a robust speed claim.

**Dominance.** CM-S minus CA-S expected block gains were −0.078, −0.383, −0.125 and −0.333. CA-S minus CM-S elapsed differences were −0.45, +1.94, +1.10 and −0.75 µs. With identical classifier rows and one validation reservation, CA-S therefore fails all-block weak dominance. No other locked comparator wins on yield overall. [Private results](tables/private.csv) and [point comparisons](tables/pareto.csv) separate matched limits from consumption. Shared simulations lack private elapsed measurements for unnamed configurations, so a Pareto claim there is unavailable.

## 8 · Statistical integrity and selection

**Historical 045 inference only.** Rebuilding 2,560 stored slot contrasts gave the same 160 parent totals and 20 paired block effects within numerical tolerance. Eight cells share each block's 16 identities. There are 320 evaluation identities across blocks and a shared training population. Masks, prefixes, repeated policies and architectures are dependent. Conditional inference assumes exchangeable blocks and joint sign symmetry within each endpoint under its null.

| Contrast | Mean / 16 | SD | Marginal 95% interval | Leave-one-block range |
|---|---:|---:|---:|---:|
| H1 independent size vs uniform | −0.409 | 0.130 | [−0.468, −0.357] | [−0.418, −0.392] |
| H2 independent size vs stability | −1.753 | 0.318 | [−1.891, −1.618] | [−1.778, −1.723] |
| H3 128 edits vs adaptive | +4.676 | 0.488 | [4.467, 4.881] | [4.629, 4.735] |
| H4 50 ms vs adaptive | +3.146 | 0.515 | [2.921, 3.361] | [3.101, 3.205] |

50,000 paired PCG64 resamples with seed 45019 reproduced the percentiles. All 20 differences have one sign per endpoint. Only two of 2²⁰ sign vectors attain the absolute maximum. Floating enumeration, exact arithmetic and the sign-count test agree. Each raw p is 0.00000190735 and Holm across four gives 0.00000762939. H4 exhausted the domain, making latency evidence inconclusive. The two losses remain decisive for 045.

**Selection history.** X1, Y1, Z2 and Decision 036 preceded 039. Its document and results first appear together at 6316257. Unpublished ordering is unknown. Twenty seeds per architecture share draws, 255 source keys recur across 320 slots per architecture, and selection required joint correctness. Archived realized counts reproduce 68 vs 23 and 56 vs 8. Expected gains were 1.880 and 2.369. Conditioning the size law on formal support differs from H1. The deeper expected p adjusts to 0.000003815 for two primary endpoints or 0.000009537 across five sensitivity endpoints.

The [79 entries](../045/families.csv) mix partial, planned and overlapping work. Their count cannot correct unknown hypothesis selection. The 045 freeze at 5076a4d preceded its confirmation. The 046 choice at 9fb5846 followed inspection of T2, T3 and prefixes. No new inferential tests or pooled confirmation claims follow from four reused blocks.

## 9 · Prior work and publication judgment

**Established foundations.** This audit uses the [archived bibliography](../../paper/review045/manuscript.md) and [045 revision](../045/revision.md). It does not establish priority against every publication.

- Darwiche and Ji (AAAI 2022) connect necessary reasons and contrastive explanations. A permission set allows some assignment on that set to reverse a decision. On an unrestricted binary cube a minimal permission witness must toggle every permitted coordinate, since an unchanged coordinate could be dropped. This equivalence needs reconsideration with multivalued edits or constraints.
- Ignatiev, Narodytska and Marques-Silva (NeurIPS 2019) connect adversarial examples and explanations via hitting sets. A minimal transversal hits every required set and has no removable member. This property alone optimizes neither nomination yield nor verification cost.
- Audemard et al. (ECAI 2023) consider domain-constrained contrastive explanations for tree classifiers. Feasibility can enter the reversal predicate. Our V is a relation to a particular source. Global feasibility alone can admit two different subjects.
- Cooper and Amgoud (ECAI 2023) study constraints in abduction. A sufficient set fixes values guaranteeing an outcome over allowable completions. Our individual reversal certificate is existential and carries additional lower-mask obligations.
- Fernández-Loría et al. (MIS Quarterly 2022) address irreducible decision-changing sets. Neither irreducibility nor the elementary lower-set argument is claimed as a new algorithm.

**External boundaries.** The corrected 044 receipt-150 triples fail minimality for any error but satisfy it for target B. That example concerns the target predicate. The receipt and speech work did not establish an independent realistic discovery advantage. No protected outcomes were revisited.

**Recommendation.** Discontinue the current paper submission. Preserve the historical manuscripts. The defensible thesis is that on these finite tasks, certification can exclude valid witnesses under compensating edits and its nomination value depends strongly on the ranking, size rule and information budget. The evidence identifies an instructive failure mode, yet the formal distinction has established foundations and the strongest new interaction remains developmental. It does not justify a new limits manuscript. Restricting wasted queries or consulting validity earlier could change yield at the price of changed information or proof costs. These possibilities carry no authorization for further work.

## 10 · Reproducibility, corrections and costs

**Custody.** The [lock](authorization.md) binds the frozen manifest. The [input list](inputs.sha256) pins twelve files. The native policy gets an opaque anchor, a predictor and random state. Only prediction calls read weights. No gradients, decoder, private labels, source maps or margins feed ranking. Fixture tests reject an extra validity argument and malformed decoder inputs. Separation is by code and trace inspection on a shared machine, without a hostile-process security guarantee.

**Correction log.** The first private adaptive fixed-budget loop incorrectly used 128 as the universe length. Independent comparison failed on the first slot before scoring. The original traces remain quarantined for the five fixed arms. The bug did not affect full, reduced or timed searches. The corrected loop limits iterations separately. All five fixed arms reran in the same relative seeded order and reverse, separately from live timing. A second assertion caught swapped reduced AD trace indices. Table analysis restarted after correcting the lookup. No outcomes, thresholds or seeds selected the fixes. Failed attempts remain charged. All 5,120 fixed replays then agreed with shared expectations within 10⁻¹².

**Costs.** Searches used 5,512,759 original and 660,480 corrected classifier rows. Verification used 357,561 including 697 before failure. Fixtures used 2,116. Total **6,532,916** against 14,791,840 prepaid and 32 million allowed. Two decoder passes including the failed slot used 715,122 evaluations. Archived witness replay used 697. Metered demand was 252,809 distinct within-run accesses, 405,205 across logical caps. All draw and tie checks reuse charged tables. No extra decoder calls. Semantic reservations totaled 2,360,000 against 9 million. Logical blind shared comparisons represent 1,130,496 final reservations and 209,928,192 classifier rows if separately executed. Only executed rows count toward physical ceilings.

The [job ledger](tables/ledger.jsonl) records 55.00 worker CPU seconds, 59.18 elapsed seconds, peak sampled RSS 326,893,568 bytes and 62,586,900 bytes of raw evidence. Compilation used 1.28 CPU seconds. Four initial trace writes took 6.58 elapsed seconds. The successful independent forward, decoder and cross-check took 253, 143 and 69 ms. Guarded times include startup and output. Ancillary setup, supervision, documentation and export are separately budgeted at up to 300 CPU seconds per phase, four hours elapsed total and 256 MiB, without a precise interactive time measurement. Even charging those allowances stays below all ceilings. Zero fits, training rows, GPU, paid calls or protected evaluations.

## 11 · Evidence index and closure

| IDs | Status | Evidence and decision |
|---|---|---|
| 01–02 | Complete | Definitions, quantifiers, proofs and lower-set restrictions in §1. |
| 03 | Complete | Compensation, strict inclusion and total loss in §2. |
| 04 | Bounded | Local source comparison in §9. Priority unresolved. |
| 05 | Complete | [Finite checks](tables/formal.json) and archived subset replay. |
| 06–08 | Complete | [Factorial](tables/panel.csv), [known](tables/known.csv) and [metered](tables/meter.csv) results. |
| 09 | Complete | Exact and upper-bound outputs and restricted generation in §4 and panel. |
| 10–11 | Complete | [Private costs](tables/private.csv), [replay](tables/replay.txt) and §10 corrections. |
| 12 | Complete | Nested certified pools and [prefix accounting](tables/history.txt). |
| 13 | Complete | Historical tests in §8. No new confirmation. |
| 14–15 | Bounded | [Chronology](../045/chronology.csv), selection and partition history. Private ordering unknown. |
| 16–17 | Skipped | [Gate failed](tables/gate.json). No new population, overlap manifest or training. |
| 18–19 | Complete | [All contrasts](tables/contrasts.csv), [Pareto comparisons](tables/pareto.csv) and assigned denominators. |
| 20 | Bounded | §7 and §10. OS jitter and shared overhead limit attribution. |
| 21 | Complete | Two decoders agree. Physical validity remains untested. |
| 22 | Closed | Discontinue submission. No automatic Decision 047. |

**Proof costs.** At the fixed point the CM-S unverified membership screen averaged 0.63 µs per assignment. Serializing and independently replaying the same candidate added 9.48 and 6.42 µs respectively. No mismatch occurred. This diagnostic cannot certify the screen alone. Adding the two costs and pro-rating the full independent validation pass gives approximately 1.22 ms elapsed per CM-S assignment before orchestration. No separate isolated startup or scheduler-interference estimate is available.

[Reproduction guide](reproduction.md) · [80 raw hashes](tables/raw.sha256) · [Frozen register](../../proposals/046/investigations.csv). The full traces remain local. No manuscript was replaced or released.
