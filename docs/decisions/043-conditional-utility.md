# Decision 043 · Does repair utility depend on the selected set?

12 December 2026 · Z2 and Z3 · Design only, no collection authorized

This local preregistration precedes new outcome collection. It is grounded in [Decision 042](042-prospective.md) and the [negative prospective result](../../results/utility/report.md) at commit `7d30748`. The previous 40 transfer networks, shifts and diagnostics are historical evidence only. The observed 4.90 versus 6.80 distinct sources motivates a test. It does not identify a cause.

**Primary question.** Does changing the other examples alter a verified example's contribution, and does intervening on conflicting gradients change the effect of a source-diversity policy? **Secondary question.** Can a predictor of these interactions improve eight-example repair on new networks and distributions?

No stage starts with this registration. A requires separate approval. B and C each require a recorded gate decision and separate authorization. A pass grants no spending or execution permission. No broad campaign, new family, API, vision data or sealed test access. Preserve all prior artifacts. Archive any protocol change as a new decision before collecting affected outcomes. After unblinding, changes are exploratory.

## Fixed experimental unit and utility

Keep Decision 042's truth, source splits, both widths, integer deployment, training, shared verified pools and repair procedure. Freeze the original selector by SHA-256 a3a5fd264ee8da134fd598843ed6f7462e690205a7115d28908244a38e3e6684. Verify the selector manifest against development artifacts. Stages A and B may load only development seeds 201–212, both architectures. Never use historical transfer rows to fit, label, set thresholds from new analyses or choose between models. Development is intentionally reused and exploratory.

For parent p, fit each set S **from the unchanged parent**, using its original 40 AdamW steps, shared replay schedule, preservation term and mean selected cross-entropy. Never warm-start from a subset. Canonicalize row order by candidate index. The empty set is continuation. Let U(S) be post-repair deployed accuracy minus continuation accuracy in percentage points. Development uses the original exact 80% independent 55% disagreement and 20% aligned mixture on 112 development assessment sources. Reuse hash-verified continuation and singleton fits. Record aligned and adverse components separately. Hold selection blind to assessment inputs and outcomes.

For distinct x,y outside S measure

\[
  \Delta(x\mid S)=U(S\cup\{x\})-U(S),\qquad
  I=U(S\cup\{x,y\})-U(S\cup\{x\})-U(S\cup\{y\})+U(S).
\]

I is the change in x's marginal gain when y joins. A positive I violates diminishing returns for this fixed procedure. A negative marginal violates monotonicity. Neither establishes a universal property of neural networks. Mean loss normalization changes the weight of earlier examples as set size increases. The same-size experiment below removes this particular ambiguity.

## A · Bounded development mechanism study

Use NumPy default_rng with SeedSequence([430, stage, seed, architecture, stream]), original architecture 0 and deep 1, stages 1–3. Sort candidate IDs before draws. Use independent streams per operation as specified below. Use independent uniform random keys in [0,1). Record candidate IDs, anchors, classes, masks, random keys and sampled sets before repair. Make no replacements for unsupported cells.

### A1 · Sampled diminishing returns

For each of 24 parents take one uniform permutation of the verified pool (stream 1). Let x,y be the first two, and R the next six. Evaluate the four corners for both S empty and S = R. Use the same x,y across contexts. With fewer than eight candidates mark that parent unsupported. This is at most **five new repairs per parent**. The two diamonds share data. They are paired observations.

Primary descriptive endpoint is the late-context fraction with I > 0.5 points. Also release all signed contrasts, all four directed edge gains per diamond, the early versus late difference, exact positive/zero/negative counts and the fraction with at least one marginal below −0.5. Flag joint rescue when both initial marginals are nonpositive and joint gain exceeds 0.5. Flag joint harm for the reversed pattern. Count weak diminishing returns separately from strict effects. The 0.5 threshold is a chosen practical scale, not a numerical tolerance. Use integer-weighted counts for exact signs. Replay every strict violation from saved checkpoints using the second integer evaluator and independent weight calculation. One verified violation refutes global submodularity on that parent's tested domain. No violation in this sample proves it.

### A2 · Fixed-size causal ablation

For each parent enumerate ordered pairs (r,n) of distinct candidates with different anchors, matching true class, edit length and minimality. For each pair find an anchor mate y of r, distinct from r. Require at least six other candidates outside both anchors. Uniformly draw one eligible triple (r,n,y) in lexicographic order using stream 2, then six distinct eligible fillers without replacement using stream 3. Keep y and fillers fixed as a seven-example context. Adding r repeats y's source. Adding n introduces a new source. The number of distinct anchors changes by exactly one. Include both counterfactual sets. No gradient or outcome filtering. Save initial gradient cosine to y, margins, singleton score and residual imbalance for each arm.

Cross this replacement with two update rules on each identical set. Standard is the registered mean gradient. In the intervention compute separate gradients g,h of the added example and y for the selected cross-entropy at each current step. If their dot product is negative, simultaneously replace them by

\[
 g'=g-\frac{g^\top h}{\|h\|^2}h,\qquad
 h'=h-\frac{g^\top h}{\|g\|^2}g .
\]

Leave zero norms and nonnegative products untouched. Replace only this pair in the sum of eight gradients. Rescale the modified sum to the original sum's norm before dividing by eight. If either sum has zero norm keep the original and flag it. Leave replay, preservation and AdamW unchanged. Use the same per-example gradient computation for both rules and verify that the standard rule recovers the ordinary mean to absolute tolerance 1e−6 per coordinate before the first step. Record activation counts, directions, norms and steps. Four new fits per supported parent. No optimizer change carries into C.

Primary mechanism contrast is the paired difference in differences

\[
 D=(U_{\rm new,standard}-U_{\rm repeat,standard})
   -(U_{\rm new,projected}-U_{\rm repeat,projected}).
\]

Use the mean of D across complete seed blocks. Require at least eight such blocks for any mechanism interpretation. Report both constituent source contrasts and both projection effects. Positive D means projection reduced the new-source advantage. Require a positive standard advantage, positive D with its two-sided 95% seed interval above zero, activation on repeated pairs and a positive repeat projection effect to describe evidence consistent with conflict relief. If projection never activates report an uninformative manipulation. If activated effects are uncertain, leave mechanism unresolved. This identifies effects of a sampled replacement policy and a gradient intervention for matched sets. Identity, representation and unmeasured severity still change with replacement. It does not identify a pure causal effect of a source label or prove mediation. No causal interpretation of observational cosine correlations.

### A decision

Cap A at **216 new repairs**, 8,640 optimizer steps, zero new parents. Report missing support for each analysis. Require at least eight complete paired seeds separately for A1 and A2 to advance. Use complete blocks for each estimate and show unsupported parents separately. Average the two architecture indicators within each seed for prevalence, and the two D values within each seed for the factorial contrast. A seed qualifies for the interaction gate when either architecture crosses the threshold. A sparse factorial sample cannot justify relaxing the match.

Advance to a B proposal only if at least four distinct paired seeds contain a late diamond with |I| > 0.5. Otherwise stop with weak or insufficient interaction evidence even if A2 is interesting. If any verified positive I or negative marginal occurs, rule out relying on monotone submodular guarantees. If sampled gains are monotone with diminishing returns, greedy remains a heuristic. Use the bounded search in B in either case to avoid assuming a theorem. Report whether the threshold is driven entirely by negative interactions. A2 determines permissible mechanism language independently of this engineering gate.

## B · Nested development prediction, contingent

If any development pool has fewer than eight candidates, record a failed support gate before B. Otherwise on the same development parents draw three independent uniform permutations (streams 1–3 in stage 2). Take prefixes of sizes zero through eight. Reuse only verified identical fits. At most 3 × 7 × 24 = **504 new repairs**, 20,160 steps. Select paths independently of A. If a prefix coincides with an A set, fit it afresh with the standard optimizer. Never import A outcomes into B. No test-time repair queries.

Fit a scalar potential F(S) with F(empty) = 0. Predict a marginal by F(S + x) − F(S). For nonempty S use size indicators 1–8, mean within-pool-centered Decision 042 features, and mean unordered-pair features. Pair features are same anchor, same class, edit-mask Jaccard similarity, parent CE gradient cosine, negative-part magnitude of that cosine and same-anchor times negative-part magnitude. Use zero pair features for singletons, zero cosine for zero norm, and interact pair features with depth. All inputs come from the unrepaired network, training draws or verified candidates. No historical predicted scores enter these fits.

Regress observed adjacent gains on adjacent feature differences. Equal total weight per parent, uniform within parent over sampled paths and steps. Retain repeated path observations with their sampling multiplicity. Divide columns by weighted root mean square across training parents, treating scales below 1e−10 as one. Ridge penalty 1 on standardized coefficients, no intercept, sum of parent mean squared losses. Fit the identical model with pair columns omitted as the nested control. No feature search. Split by seed into folds 201–204, 205–208, 209–212, keeping architectures, contexts and labels together. Fit every scale and coefficient on the other two folds. This checks new parents conditional on shared development sources.

Gate B on out-of-fold absolute error for the seventh-to-eighth transition. Average the three path errors within parent and both architectures within seed. Require all 12 seed blocks, at least 5% lower mean error than the no-pair model and strictly lower error on at least eight seeds. Zero control error fails the gate. Publish all fold errors, signed calibration and early-step errors. This is a screening criterion, not a significance claim. Failure stops transfer. On success refit once on all development paths. Freeze both models, coefficients, feature scales, tie rules, generation code, scoring code, environment and hashes before creating any transfer parent.

## C · External predictive test, contingent

Use 20 fresh paired seeds 43001–43020 with both Decision 042 architectures. Generate parents and blind pools anew. Preserve the original disjoint development and transfer source partition. Transfer sources are historically studied synthetic sources. Novelty is in parents, draws and shifts. No claim of an untouched source population or new task. Verify parent hashes against the historical manifest for collisions without importing historical outcomes. No replacement seeds.

Use two new nuisance distributions. In order (neither wrong, first only, second only, both wrong), use probabilities (0.05, 0.45, 0.45, 0.05) and (0.10, 0.05, 0.25, 0.60). In the second distribution exchange the two single-error probabilities when the source label is one. Average uniformly over the 16 assignments in each cell and 112 sources. Use exact weights with denominator 320 per source. Score aligned separately. These laws are unavailable to selectors. Keep the scoring process isolated until rankings, active masks and all checkpoint hashes are committed.

### Frozen policies

Every selector receives the same verified pool and pre-repair measurements. Select exactly eight unique examples without replacement. Use one random tie key per candidate from stream 10, smaller first. Resolve residual ties by index. For set ties use lexicographically sorted tie keys then indices.

|Policy|Rule|
|---|---|
|Random eight|First eight by tie key.|
|Individual utility|Top eight by frozen Decision 042 score.|
|Source-diverse random|Traverse random order once taking the first candidate per anchor, then fill from skipped candidates in order.|
|Utility plus diversity|Same rule in descending individual score order.|
|Gradient-aware|Start with highest individual score. Then maximize individual utility percentile minus mean absolute CE gradient cosine with selected examples. Use (ascending average rank − 1) divided by (pool size − 1), assigning equal ranks to ties. This penalizes both conflict and parallelism.|
|Conditional marginal utility|Maximize the frozen full F over 256 uniformly sampled size-eight sets from stream 11, the individual set and the set obtained by eight greedy predicted marginal additions. Draw each uniform set without replacement internally. Retain duplicate proposals and count them. Report the number of unique sets and model evaluations. No claim of exact maximization.|

Use all verified as a separate higher-data reference and continuation as the common zero-example baseline. If fewer than eight are available record the shortage and run all available for every selector, including empty continuation if needed. Report these outcomes separately. Require all 20 complete seed pairs with eight available for confirmatory success. Never silently exclude a seed or pad with duplicates. Cap C at 40 parents, 320 branches and 12,800 repair steps. Use identical active counts for the six policies, identical padded tensors, replay, loss scaling and steps. Search and fitting costs differ. Time them separately. The comparison tests whole policies and cannot isolate the advantage of extra search. B's paired model ablation tests the predictive contribution of interaction features.

### Endpoints and reporting

Primary endpoint is shifted deployed accuracy averaged equally over the two new shifts and architectures within seed. Test conditional minus each of the other five eight-example policies using two-sided exact paired seed sign flips under sign exchangeability and Holm correction across five tests. Require all effects positive and all adjusted p below .05 for superiority. No claim based on beating only a subset. All-verified and continuation are descriptive. Alignment is a separate reported tradeoff. Do not describe an accuracy win as preservation.

For each parent and policy publish both shifted accuracies, worst shift, aligned accuracy, corrected and regressed counts on the 7,168 unique assessment assignments relative to the parent and continuation, aligned counts on 1,792 assignments, weighted gain and loss by shift, verified-pool correction counts, distinct sources, class balance and improvement over continuation per active example. Undefined for zero active examples. This ratio is descriptive and does not estimate a causal marginal. Report acquisition queries, training and selector inference CPU and wall times, search counts, peak memory, repair times, audit times and failed attempts separately. Include development labeling cost even if amortized. No paid spend.

For A, B and C use 50,000 paired seed bootstrap draws (stream 90 with seed and architecture set to zero within each stage) for descriptive 95% percentile intervals. In C additionally resample the seed × assessment-source rectangle 5,000 times with stream 91, preserving all completions, architectures, shifts and arms. Keep the training and acquisition pools fixed. Never treat witnesses, branches or sources repeated across parents as independent trials. Report raw seed values, absolute effect sizes, sign counts, ties and uncertainty even after a failed gate.

Before each stage record hashes and expected counts. Independently replay truth, source preservation, deployed predictions, admissible-domain minimality, sample construction and weight normalization. Log every mismatch, nonfinite value, missing checkpoint and unsupported comparison. Stop on integrity failure, preserve partial outputs and require a documented correction before resuming. No outcome-driven reruns, fallback thresholds, additional seeds or transfer retuning. Publish negative and inconclusive results in the same ledger.
