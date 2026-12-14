# When does a refutation teach a network something new?

**ReasonForge · LR-12 through LR-14 · 14 December 2026**

The combined formal policy exposed **187** defective initial reasons, compared with **153** under exact posterior entropy. Its neural error after eight additional labels was 15.47% versus 16.72%. The paired difference of −1.25 percentage points had a 95% interval from −5.31 to +2.81. The planned learning criterion failed.

![Held-out neural error after each acquisition](learning.png)

**Three outcomes diverged.** Discovering more defective regions, identifying the target function and learning an accurate neural approximation are distinct objectives. Exact entropy identified all 40 targets within seven queries under the declared hypothesis class. Retraining on those examples still made errors. Compiling the uniquely identified function into threshold gates reproduced it exactly. The compilation result depends critically on the supplied family.

This pilot uses synthetic Boolean tasks. It provides no estimate of expert annotation time, visual semantics or open-world performance. No external services or releases were involved.

## 1 · Provenance and mathematical contracts

**LR-11 audit.** The training masks in mechanisms/design.py were hitting sets built from differences to oppositely labeled training examples. The call preceded model fitting in mechanisms/experiment.py. The trained network's exact primes were computed in measure after fitting. LR-11 therefore tested relations inferred from partial supervision. It did not ask an oracle to challenge the current neural classifier.

**LR-12 change.** For each current 6–12–1 tanh classifier, enumerate all 64 inputs at strict positive logit threshold. A partial assignment is sufficient if all completions have the same prediction. Enumerate all 729 partial assignments and retain monochromatic cubes where dropping any fixed literal admits the other class. The disjunction of applicable primes describes the anchor's complete reason. Minimal sets of input changes reversing the prediction give the dual necessary clauses. The historical extractor independently checks the two normal forms at the initial anchors.

For a predicted class c and a model prime R, the neural guarantee is universal over its cube. Semantic validity requires that the independent target also predict c for every member of the declared domain satisfying R. An SMT solver checks for a counterexample using a six-bit input, explicit membership in the 48-point acquisition pool and a separate Boolean target formula. A satisfying assignment is replayed. Unsatisfiability certifies only this domain.

No target formula, audit result or reserved label is sent to a selector. Query-time status comes only from disclosed labels. An empty intersection is excluded. With no labels in the region status is unknown, with only supportive examples it is partial, with exhaustive support legitimate, and with any counterexample defective. A model prime can be semantically defective while remaining a correct explanation of that classifier.

## 2 · E01 and E03 · What is known?

Forty distinct targets were drawn uniformly without replacement from 2,322 distinct nonconstant truth tables. The family consists of disjunctions of one or two signed terms of width one or two. This is strong shared prior knowledge. Each parent has eight initial labels, forty further eligible inputs and sixteen randomly reserved inputs. Only deployed model behavior can be enumerated across the entire cube during formal extraction. No reserved ground truth is supplied for training or selection.

Across the 614 initial primes with nonempty pool intersection, 127 started unknown, 486 partial, one legitimate and none defective. With all pool truth available to the separate audit, 301 had a replayed counterexample and 313 were valid. Only 300 were valid on the full cube. All SMT answers matched direct enumeration.

**An example.** For seed 12001, fixing bits 0, 1, 3 and 5 to one guaranteed neural class zero. Neither of the two pool completions had a known label initially. Region mass was 2/48. Among compatible functions the probability of a valid rule was 32/75. Exhaustive checking certified it on the pool. The full cube contained a semantic counterexample.

**Four quantities.** Input mass is the fraction of pool points in the region. Network confidence is the sigmoid of absolute logit at a single point. The neural certificate is a deterministic statement about all completions. Semantic probability uses a separate sum-product computation. Each hypothesis contributes the product of agreement indicators for all observed labels. The numerator adds agreement with the proposed rule at every domain member. Divide its sum by the evidence sum. We checked this exact finite weighted count against filtering the hypothesis table.

This is an explicit arithmetic circuit calculation over enumerated hypotheses. No learned PSDD or scalable compilation result is claimed. The prior is uniform over functions, not syntactic descriptions. Repeated regions within one parent are dependent.

## 3 · E02 · What should be asked next?

Initial training uses Adam at 0.04 for 40 updates. After every new answer the network takes ten full-batch steps on all known labels from current weights with fresh optimizer state. Policies share starts, pools, label cost, update schedule and tie order. Each has access to the same family. The margin policy minimizes absolute logit. The committee samples eleven compatible functions with replacement. Exact entropy uses the entire version space.

For each unused point let H be binary entropy of its posterior label. Prime scores multiply H by one plus the expected number of previously unrefuted current classifier primes contradicted there. Necessary scores multiply H by one plus the fraction of initial anchors for which the point is a minimal reversal endpoint under the current network. Combined adds both bonuses inside the multiplier. The original cohort remains fixed for evaluation even as the selection primes change.

|Policy|Error +4|Error +8|Target identified / 40|Original defects found|Selection ms|
|---|---:|---:|---:|---:|---:|
|Random|27.03%|20.78%|9|104|13|
|Margin|24.06%|18.13%|17|153|13|
|Committee|21.25%|16.41%|40|137|20|
|Entropy|20.78%|16.72%|40|153|13|
|Prime|18.44%|15.16%|40|174|58|
|Necessary|22.34%|15.47%|40|139|202|
|Combined|18.44%|15.47%|40|187|241|

Initial mean error was 31.25%. The primary combined versus entropy comparison yielded 15 wins, 10 ties and 15 losses. We required at least two points of gain with a paired upper endpoint below zero. The smaller mean error of prime alone was secondary.

Time totals cover 320 selections per row, excluding common version filtering, network inference, post-selection audits and training. Each policy spent about 0.41 s on updates. The comparison matches label budgets, not computation.

## 4 · E04 · A question is not a cost unit

After eight queries combined left 33 original regions unknown, 388 partial, 6 exhaustively supported and 187 refuted. Entropy left 49, 405, 7 and 153 respectively. Combined found 0.85 extra defective primes per parent, with an exploratory paired 95% interval of 0.23 to 1.50. Only 123 of its 320 queried points were current prediction errors, versus 121 for entropy. Overlapping primes allow one witness to refute several claims. Counts of primes are not counts of independent defects.

**Rule teaching.** A separate teacher ranks initial classifier primes by posterior refutation probability, then by smaller remaining region, then mask order. It scans a region until a witness, complete support or exhaustion of the shared budget. Already known labels are cached. Every inspected label is disclosed. A positive rule is certified only over the pool. Leftover budget goes to entropy queries.

|Transcript|Requests|New label reads|Unique target identified|Mean remaining bits|
|---|---:|---:|---:|---:|
|Pure point entropy|320|320|40/40|0.00|
|Rule-first|139|320|15/40|1.21|

The second row comprised 98 refutations, 15 confirmations, 22 incomplete scans and four fallback point requests. Total local acquisition times were about 13 ms for rule-first and 24 ms for points. These small measurements exclude the human cost of checking a rule. Neither policy received free universal knowledge.

**Separate relation probes.** For each parent and each bit, compare a pool pair differing only in that bit. 188 of 240 first pairs agreed. Checking every available pair until the first disagreement cost 4,590 endpoint reads without caching and supported conditional invariance in only 108 cases. Single-pair checks cost 480 reads. These diagnostics supplied no training labels.

## 5 · LR-13 · Correcting the specification before synthesis

For each transcript retain every hypothesis agreeing with all sixteen labels. Choose one minimizing disagreements with the initial model over the acquisition pool, breaking ties by fixed enumeration order. This is the corrected specification. Evidence consistency does not guarantee correctness outside the observed labels.

|Method|Entropy transcript error|Rule-first transcript error|
|---|---:|---:|
|Ordinary neural fit from initialization|15.47%|17.19%|
|Warm-start retraining|17.19%|17.66%|
|Warm with certified-region penalty|17.19%|17.81%|
|Student from corrected teacher|1.25%|11.09%|
|Hybrid unanimous override|0.00%|9.38%|
|Direct threshold synthesis|0.00%|10.00%|

Each column shares the same disclosed labels. Both transcripts use eight initial and eight new labels. The neural arms take 80 additional Adam steps. The rule penalty adds BCE over the union of fully supported original regions in the rule transcript. The point control has no explicit rule certificates. The student learns the teacher's labels on all 48 pool inputs, including inferred labels. The hybrid uses the warm classifier wherever compatible functions disagree. Family access is shared but exploiting the family is a substantive algorithmic advantage.

**Exact compilation.** Encode inputs as ±1. Each hidden unit sums signed literal matches and adds one minus the term width. The sum is positive exactly when all literals match. Threshold the sum of the two binary units above one half. Repeating a term implements a single conjunction. We verified all 2,322 family functions on every input.

All methods fit the sixteen labels. Student fidelity on the 48 pool inputs was 100% in both arms. Its nonzero test error with a correct teacher shows the difference between fitting the teacher on seen inputs and compiling it exactly. Perfect entropy-transcript synthesis follows from unique target identification in a realizable family. This is a ceiling, not evidence of a formal acquisition advantage.

## 6 · LR-14 · Information and its limits

Let T be the unknown target and M the fully specified deployed network. If R is a deterministic function of M and x under a fixed domain and extraction procedure, then H(R given M,x) = 0. Consequently I(T, R | M, x), meaning the conditional mutual information between T and R, is zero. Conditioning also on D leaves that conclusion intact. The result changes if extraction consults additional semantic annotations. It says nothing about the cost of finding a useful property of M.

For a noiseless query at u, expected posterior entropy reduction is H(T(u) given D). An exact one-step entropy maximizer cannot gain more expected target information by multiplying that score by an explanation bonus. The bonus can change ties, regions challenged and downstream optimization. Combined surrendered about 0.012 bits per decision relative to the best available one-step entropy on its own histories. This does not give a multistep optimality theorem.

**Three-function example.** A, B and A ∨ B agree on 00 and 11. Under equal prior probabilities either disagreement point splits the hypotheses one against two, giving 0.918 bits. One label can resolve the singleton branch. The other branch requires a second query. Expected cost is 5/3 labels, worst case two. See teaching.html for an offline demonstration.

**Misspecification stress.** In all 40 starting pools there existed an unlabeled point on which all surviving functions agreed. We constructed an alternative target by changing just that point. It preserves all observations and violates a family-certain label. Adding its answer empties the version space. This is an adversarial construction, not an empirical misspecification frequency. Without restrictions on T, two completions of partial evidence can disagree on any unseen member of a rule. No proof from those observations alone resolves its universal validity.

## 7 · Scientific disposition

**Established here.** The original network supplied testable hypotheses. A limited independent budget refuted more original prime conditions under combined guidance than under entropy in this sample. Rule-first questioning reduced the number of requests but consumed the same number of inspected labels and left more unresolved hypotheses. Exact symbolic knowledge and successful gradient training diverged substantially.

**Not established.** The primary neural improvement criterion failed. There is no demonstrated general advantage over active learning, no scalability claim for enumerated inference and no estimate of human rule annotation cost. The difference in refuted primes is exploratory, with no multiplicity adjustment. Direct synthesis uses a particularly convenient known grammar. A learner facing an incomplete grammar or noisy answers cannot inherit its guarantee.

**Recommendation.** Preserve the separation between discovery yield, information gained about the target and fidelity of the resulting learner. The most useful unresolved question is whether a refutation teaches a meaningful distinction that survives a change of representation or of the hypothesis family. Counting overlapping certificates alone cannot answer that question. No successor campaign has been initiated.

### Evidence

The local package contains protocol.md, reproduction.md, queries.csv, status.csv, cohort.csv, proofs.csv, motion.csv, performance.csv, answers.csv, batch.csv, relations.csv, synthesis.csv, transfer.csv and limits.csv. Primary uncertainty uses paired target resampling, never individual terms. Fresh policies share the same parent seed. The two rule transcripts and all synthesized models are available for local replay.
