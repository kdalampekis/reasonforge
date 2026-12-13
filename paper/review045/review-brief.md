# ReasonForge · Questions for Professor Darwiche

*Private discussion draft · No external distribution authorized*

**Is the empirical contrast informative enough for a formal-XAI audience once the existing theory of constrained explanations is taken into account?** This is the central judgment we seek. We would welcome a recommendation to narrow or discontinue the paper if the comparison adds too little.

The previous manuscript found an advantage on a single synthetic task. A locked challenge on four mechanisms contradicted the extension to independently assigned edit sizes. The tested certified policy did win against one adaptive implementation at 128 queries. The paper now asks why the answers differ and which predicate a tester should minimize.

## Four points for critical review

1. **Predicate and domain (§§2–3).** Does the source-relative constraint call for minimal admissible flips, or should we reserve “explanation” for minimal changes to the classifier decision? Is the distinction already fully captured by constrained contrastive explanations or abduction? We see the inclusion as elementary. The empirical issue is total witness loss on 147 of 640 encoded-identity slots.
2. **Exploration versus filtering (§§5–6).** At 128 edits the certified procedure scored 6.375 per 16, sampling from all flips on its own prefix scored 4.318, and the tested adaptive search scored 1.699. Does the retrospective middle comparison sufficiently delimit the claim? Which omitted baseline most threatens the interpretation?
3. **What should grow with budget (§6)?** Coverage of valid candidates rose while the chance that one uniform nomination was valid fell. Is the single-slot metric appropriate when validation is expensive? Would a different operational question better motivate this comparison?
4. **Increment beyond prior work (§§2, 7).** Does the combination of a checked failure of witness preservation, a support-loss decomposition and the reversal across task mechanisms justify an empirical paper? Which prior work should most change our framing?

## Evidence to inspect first

* Table 1 gives every subset of a compensating edit. The full witness file permits checking that no other minimal flip was valid.
* Table 2 contains the four primary results. H1 and H2 both lost in every block. The prespecified negative decision stands. The H4 time ceiling never bound.
* Figure 1 distinguishes candidate coverage from a single draw. The same archived prefixes support both quantities.
* The independent check uses existing classifier outputs. It does not certify real-world semantics, causal attribution, physical latency on another machine or training reproduction.

A useful review would identify the strongest supported claim, any fatal objection, and the closest existing treatment. No reviewer endorsement is assumed.
