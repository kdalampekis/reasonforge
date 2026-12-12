# Probabilistic reasoning alongside logical verification

This is an additive architecture specification. The original [research program](architecture.md) and all earlier acceptance gates remain in force. [First results](../results/discovery/report.md) are scoped to small binary domains.

## Semantics

Let f be the classifier actually evaluated, Y the independent target, R a matched conjunction, and P a declared distribution. A logical guarantee quantifies over every admissible assignment. A probabilistic explanation requires P(f(X)=c | R) ≥ 1−ε with P(R)>0. This is the same-decision probability criterion. We search cardinalities directly on finite domains. We do not reproduce the scalable search implementation of [Wang, Khosravi and Van den Broeck](https://ijcai.org/proceedings/2021/424).

The conditional gap is P(f(X)=c | R) − P(Y=c | R). The joint risk is P(R, f(X)=c, Y≠c). Their relationship simplifies to risk = coverage × gap when f always returns c on R. A different policy can change P without changing the logical proof. Probability one may leave countermodels at zero-mass inputs. Impossible conditioning raises an error. A most probable witness reports its original joint mass. Tied witnesses are valid. Paired dependency risk is the mass of rows where the decision differs under the explicitly supplied twin map.

## Circuit contract

The [compiler](../src/reasonforge/probability/circuits.py) uses little-endian assignment IDs, 1–16 binary variables and a right-linear vtree. Each internal decision partitions on the next bit with complementary literal primes. Its subs represent the remaining suffix. False branches are retained with zero weight. Equal suffix nodes are shared bottom-up. This is a restricted SDD and PSDD construction in the spirit of [Kisa et al.](https://web.cs.ucla.edu/~guyvdb/papers/KisaKR14.pdf). It supplies no general vtree optimizer, external format compatibility or large-domain compilation bound beyond explicit enumeration.

Literal products use disjoint variables. Every live branch covers the same remaining scope. Complementary literals guarantee disjoint support. Each PSDD branch probability is its compatible mass divided by the parent mass. Exact arithmetic uses fractions. The arithmetic evaluator sums branch products for evidence and uses max-product plus traceback for MPE. One evaluation is linear in the stored nodes apart from arithmetic cost. The finite compiler, intersection and probability-threshold search can be exponential. Hash-consing may help repeated substructures.

Training options include normalized complete counts with smoothing on valid worlds, an exact posterior expected-count update for partial observations, topologically ordered binary Bayesian-network tables, and gradient training of a separate class-conditioned product of categorical pairs. The latter uses a normalized class prior, softmax probabilities for each pair and optional singleton and discriminative cross-entropy over log joint scores. Its float outputs are estimates. Its hybrid variant adds the frozen neural prediction as a feature. This does not turn the original neural network into an exact probabilistic model.

The trusted [tool registry](../src/reasonforge/discovery/scientist.py) exposes compilation, weighted counting, learning, evidence, MPE, marginals, explanation extraction, counterexamples, dependency risk and repair. Programs own the model and evidence. A provider may return only a validated choice and hypothesis. The current adaptive campaign invokes the coverage tools and presents bounded observations. Arbitrary provider-selected circuit queries are not enabled. PR12 currently compares programmed selectors.

## Validation boundary

Tests compare all 243 partial assignments on a five-variable constrained fixture against independent summation and maximum lookup. Additional tests cover structural zeros, evidence conflicts, normalized posterior updates, support-preserving repair, discriminative learning and explicit threshold counterexamples. In the D0 runs, direct counts recheck target risks and thresholds. In the D0 and D4 joint model, oracle truth restricts support. This is a diagnostic scenario only. Active selection uses a separate training-only classifier. No modeled probability upgrades an UNKNOWN verification result to a proof.
