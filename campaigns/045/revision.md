# When does filtering for minimal prediction flips help counterexample discovery?

*Proposed replacement manuscript for specialist review · Decision 045 · Separate from the accepted historical candidate*

## Abstract

A classifier may change its decision after an edit that changes the underlying subject. We study which prediction change to nominate when a separate identity check determines whether the edit exposes a failure. In a prior Boolean task, sampling inclusion-minimal flips outperformed resampling a flip of the same size. In a newly generated panel of four tasks and two network architectures, restricting nominations to inclusion-minimal flips lost 0.409 validated hits per 16 slots relative to uniform flips at independently assigned sizes. An informed ranking widened the loss to 1.753. In contrast, a small-edits-first certified policy outperformed one adaptive search by 4.676 hits at 128 edited queries. Missing candidates at assigned sizes explained most of the first deficit. A nonlinear identity constraint also yielded valid flips with no valid minimal witness. These findings limit the case for minimality as a general ranking rule.

## 1. Question and prior work

An edit is inclusion-minimal when it changes a decision and no proper subset changes it. A minimum-cardinality edit is a different object, since minimal edits can coexist at several sizes. The connection between explanations and adversarial examples is established in [Ignatiev et al.](https://proceedings.neurips.cc/paper/2019/hash/7392ea4ca76ad2fb4c9c3b6a5c6e31e3-Abstract.html). [Fernández-Loría et al.](https://doi.org/10.25300/MISQ/2022/16749) treat irreducible sets of decision-changing inputs. [Olivier and Raj](https://proceedings.mlr.press/v202/olivier23a.html) motivate studying the availability of perturbations beyond a binary robustness indicator. Our empirical question concerns how the size law and the set of available flips affect the probability that a selected change preserves independently defined identity.

## 2. When minimal witnesses exist

Let F contain all nonempty masks of at most three bits reversing the decision at a correctly classified input. Let M contain its inclusion-minimal elements and let V contain the identity-preserving masks. If V is closed under taking subsets, then F intersects V exactly when M intersects V. To see this, descend from any valid flip to a smaller flipping subset until none remains. Every step preserves validity. The converse follows from containment.

This argument guarantees existence only. A valid pair might contain a valid singleton. A policy required to nominate a pair cannot use that singleton and may have no other admissible choice. Under nonlinear identity constraints, even existence can fail. Changing two encoded fields together can restore an identity that either change alone disrupts.

For each size k write Fₖ and Mₖ for the two pools. Let v be the valid fraction, defined as zero for an empty pool. Given a shared probability distribution w on size, the yield difference is the sum over k of wₖ times [v(Mₖ) − v(Fₖ)]. When both types are present, the bracket equals the nonminimal fraction times the difference between valid fractions in the two disjoint types. Empty Mₖ incurs the entire negative v(Fₖ) term. This accounting separates coverage losses from ranking among available alternatives.

## 3. Design

In the earlier 14-bit majority-nuisance study, the control inherited the size sampled by uniform selection from M. Across 20 deeper-network seeds the expected gain was 2.369 per 16 [2.034, 2.716]. The original architecture yielded 1.880 [1.601, 2.152]. The research program examined many policies before selecting this question. We retained these outcomes as development evidence and locked a separate challenge before observing confirmation outcomes.

The challenge used 16-bit inputs with ten latent source bits and two three-bit majority codes. T0 labels are a disjunction of two conjunctions. T1 uses parity. T2 shares the T0 label and correlates nuisance errors. T3 encodes two identity bits by XOR with conjunctions of nuisance bits and incorporates the decoded bits in the label. Deployment uses CPU float64 inference from saved neural parameters. A separate checker decodes identity and label. The [protocol](../../proposals/045/README.md) specifies the training distribution, model widths, independent seeds and exclusions.

Each of 20 confirmation blocks assigned 16 disjoint sources to all four generators and both ReLU and tanh classifiers. There were 160 fresh parents and 2,560 paired slots. A clean error or unavailable nomination scored zero. H1 and H2 assigned equal probability to sizes 1–3. Both policies had the complete 696-edit decision table. H1 compared uniform selection in Mₖ with uniform selection in Fₖ. H2 compared the same minimal policy with the flips in Fₖ maximizing the proportion of flipping one-coordinate replacements. Ties were integrated exactly.

H3 and H4 compared private cold searches. The certified policy inspected increasing cardinalities and sampled uniformly among certified minima seen. The adaptive policy favored coordinates associated with prior flips and sampled uniformly among observed flips. Neither received validation feedback. Each slot averaged two randomized orders. H3 imposed 128 edited calls. H4 imposed 50 ms each of CPU and wall time and an upper bound of 696 edits. We averaged parent differences equally within each block. We used 50,000 block resamples and two-sided sign enumeration under conditional joint sign symmetry, adjusting four comparisons by Holm.

## 4. Findings

| Comparison | Expected gain per 16 | 95% paired interval |
|---|---:|---:|
| H1 · independent size vs uniform | −0.409 | [−0.468, −0.357] |
| H2 · independent size vs informed | −1.753 | [−1.891, −1.618] |
| H3 · 128 queries vs adaptive | +4.676 | [4.467, 4.881] |
| H4 · shared time ceiling vs adaptive | +3.146 | [2.921, 3.361] |

Every block favored the same side within each comparison. Each adjusted p was 0.000007629. Conditioning on making a nomination would reverse H1's direction, since minimal selection achieved 28.83% versus 25.70% conditional success but missed 40.29% versus 23.05% of allocated opportunities before validation. Missing minimal support contributed −0.397 of the overall −0.409. Even when the control inherited the minimal size distribution as in the earlier study, the fresh panel averaged −0.192 per 16.

The correlated-nuisance task favored minimal nominations on both fixed-size comparisons. Both architectures showed the opposite pattern on the other three tasks. In 147 of 640 nonlinear-identity slots a valid flip existed but every inclusion-minimal flip violated identity. The per-task results suggest that validity geometry and candidate availability deserve explicit reporting in evaluations of explanation-guided testing.

All timed runs completed enumeration before the shared deadline. The timed advantage therefore compares different terminal distributions on the full set. Uniform sampling of minima beat uniform sampling of all flips, which disproportionately selected triples. The advantage disappeared when both inherited the same size law. At the earlier 128-query snapshot, a retrospective calculation on identical certified prefixes gave 6.375 hits for minimal filtering and 4.318 for uniform selection among observed flips. The adaptive policy scored 1.699. The search ordering and terminal filter both contributed to the observed policy contrast.

## 5. Limits and conclusion

The fixed-size losses contradict the proposed broader nomination advantage. The positive search comparisons apply to specific policies and budgets. More complex interventions, equal time consumption and causal effects of a proof remain open. The study varies several properties relative to the historical experiment. Training checkpoints and decisions were checked internally, without external replication. Source roles are known by construction and may poorly represent real semantic judgments.

An earlier receipt probe found the same eight eligible source–engine failures under all six rules. Speech lacked independent intelligibility evidence. The planned natural-image comparison lacked a verifiably untouched cohort and was skipped. These studies provide no positive evidence of general transfer.

A credible evaluation of minimality-aware nomination should report the size law, probability of returning any candidate, validation yield per allocated slot and private cost of generating candidates. An apparent advantage under one such comparison need not survive the others.

[Full report, supporting tables, negative findings and provenance](report.md)
