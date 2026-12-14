# When do explanations change what a network learns?

**Three matched follow-ups to LR-16 · 14 December 2026**

A learner can use a conflict among observations to choose a teacher. Does that choice improve predictions once all learners can see the same features? Does the advantage persist when a learner can ask for more evidence?

**The choice of comparator changes the answer.** With clean observations, using all minimal conflicts reduced student error relative to prediction distance in two designs. Probabilistic selection achieved nearly the same error. Adding conflict information to a probabilistic decision rule yielded no improvement with uncertain labels.

| Main comparison | Error difference in points | Paired 95% interval | Wins / ties / losses |
|---|---:|---:|---:|
| E1 · matched student vs distance | −2.03 | [−4.22, −0.16] | 5 / 32 / 3 |
| E2 · third update vs distance | −5.47 | [−9.90, −1.30] | 7 / 17 / 0 |
| E3 · bonus vs probability | +0.13 | [0.00, +0.39] | 0 / 23 / 1 |

Negative differences favor structural guidance. E1 and E2 meet the local protocol's practical criterion of at least two points lower error with an upper endpoint below zero. E1 clears the magnitude requirement by just 0.03125 points. E3 fails. Each row represents a distinct question.

### What the network actually learned

In E1, all 640 trained networks reproduced every teaching label. In 628 fits they reproduced the symbolic teacher on the entire six-bit domain. The primary comparison has the same held-out error as the symbolic comparison for each student. This is evidence that the network can carry through the teacher's choices. There is little room here to identify any additional advantage from neural optimization.

### Research decision

Retain the clean comparison with distance as a bounded observation. There is insufficient evidence for a general learning advantage from Complete Reasons or for adopting the tested controller. The negative comparison with probability matters because it tests whether the logical structure adds value beyond an alternative use of the same observations.

## Two different objects of explanation

### Reasons for a classifier decision

For a trained classifier on six binary inputs, evaluate its hard decision on all 64 assignments. A sufficient term fixes input literals so every completion gives the same decision. A prime term loses that guarantee if any literal is removed. At an input, the applicable prime terms describe alternative sufficient explanations. E2 recomputes the terms for both classes before and after each update and checks for disagreement with known labels.

These terms explain the trained network. They are measured diagnostics. The network's hard predictions affect queries and teacher selection. No policy here directly optimizes over neural prime terms. Predictions across the cube require no held-out labels.

### Reasons for rejecting a family

The base family H₀ consists of 100 Boolean functions on the first five bits, each a disjunction of at most two positive conjunctions of width at most two. For each hypothesis h let E(h) contain the observation indices on which it errs. A selected set S rejects H₀ exactly when

**B(S) = 1 if and only if S intersects E(h) for every h in H₀.**

An inclusion-minimal such S is a MUS. Each chosen index has a witness hypothesis whose only error on S is that index. A minimal correction set (MCS) is an inclusion-minimal E(h). Deleting those observations admits h. Conversely any deletion that restores consistency contains an E(h). The rejection function therefore has MUS as prime implicant supports and minimal error sets as prime clause supports, including the constant-false case with an empty deletion.

This established duality concerns recorded observations. At fixed observations and H₀, retraining leaves these conflicts unchanged even if every classifier decision changes. A conflict alone cannot distinguish a wrong label, missing input or insufficient family.

### From proof to choice

Extensions allow an extra term, a wider conjunction, XOR forms or a sixth sensor. They contain 335, 245, 140 and 201 functions respectively, with 621 distinct functions in their union. All-MUS ranks by the fraction of conflicts that an extension can fit separately. Different witnesses may cover different conflicts. Full coverage need not imply a single consistent teacher. Smaller families break ranking ties. Within a selected family the teacher minimizes observation errors then disagreement with the parent on the pool.

## E1 · Matched neural students

We reused 40 scored LR-16 tasks, ten per extension. For each clean or single-flip history we fixed the parent, 16 recorded labels, 48 teaching inputs, 16 evaluation inputs and student initialization. Every student used a double-precision 6–12–1 tanh network, binary cross-entropy and 80 full-batch Adam steps at 0.04. Only the policy-dependent teaching targets could vary within a comparison.

The shared rule exposed the sixth bit and required the sensor extension when the same first five bits had conflicting labels. This happened on seven clean and ten corrupted histories. Otherwise that bit was fixed to zero and the extension excluded. A second condition always hid it. A consistent base family was retained. The common ranking calculation used the original LR-16 machinery including a 0.10 label-error model for the likelihood comparator. The shuffled control permuted observation identities in the conflicts, preserving their sizes and overlap structure.

| Student error (%) | All MUS | Distance | Probability | Shuffled |
|---|---:|---:|---:|---:|
| Clean · shared rule | 8.44 | 10.47 | 8.59 | 10.31 |
| Clean · hidden | 12.50 | 14.22 | 12.50 | 14.38 |
| One flip · shared rule | 17.66 | 17.81 | 16.88 | 17.81 |
| One flip · hidden | 14.84 | 16.41 | 14.53 | 15.16 |

### How much changed?

The clean shared comparison yielded 54 versus 67 mistakes over 640 held-out decisions. All-MUS corrected 101 previous errors and introduced 14, versus 89 and 15 for distance. On 32 tasks both teachers provided identical training targets and paired networks gave identical decisions. Relative to probability the difference was −0.16 points [−1.88, +1.09], with one win and four losses. Relative to shuffled conflicts it was −1.88 [−3.44, −0.63].

With one flip the difference from distance shrank to −0.16 [−2.03, +1.09]. Probability led all-MUS by 0.78 points [0.16, 1.56], a secondary result. Shared access removes the original sensor imbalance but also forces identical choices on collisions. A false conflict can itself trigger access. No sensor acquisition benefit follows from this design.

## E2 · Three successive updates

We sampled 24 distinct new targets outside H₀ and the LR-15 and LR-16 truth tables, six per extension. Each parent trained for 80 steps on 16 clean labels. All arms saw all six features. Each cycle requested one new label maximizing disagreement probability with the current hard decision under a uniform prior over distinct union functions and a 0.06 independent error model. The actual answer was exact. Each learner kept every answer.

After the query, each symbolic policy kept H₀ if feasible or ranked extensions by conflict coverage, closest pool prediction or mean likelihood. Students trained on 48 teacher outputs. Verified replay trained on all confirmed labels, doubling the weight of current mistakes. Each update used the previous weights and a fresh Adam optimizer for 40 steps. Equal queries and steps allow different supervision and different queries.

![Held-out error across three updates](trajectory.png)

| Policy | Initial error | Cycle 1 | Cycle 2 | Cycle 3 | Final accuracy |
|---|---:|---:|---:|---:|---:|
| All MUS | 20.83% | 7.03% | 5.47% | 2.34% | 97.66% |
| Distance | 20.83% | 10.68% | 9.64% | 7.81% | 92.19% |
| Probability | 20.83% | 7.29% | 5.73% | 3.39% | 96.61% |
| Verified replay | 20.83% | 15.89% | 9.64% | 5.99% | 94.01% |

All-MUS gained 13.80, 1.56 and 3.13 accuracy points successively. Its paired error differences from distance were −3.65 [−8.07, +0.26], −4.17 [−8.33, −0.52] and −5.47 [−9.90, −1.30]. Later gains coexist with continuing acquisition. This design cannot isolate a benefit of repeating explanation extraction itself.

## E2 · Where the advantage came from

Each cell below counts previously correct predictions lost and previous mistakes fixed on the same 384 held-out inputs, relative to the preceding state. The last column counts initially correct inputs wrong at cycle three. Summing losses would count some reversals more than once.

| Policy | Cycle 1 lost / fixed | Cycle 2 | Cycle 3 | Final losses vs parent |
|---|---:|---:|---:|---:|
| All MUS | 7 / 60 | 7 / 13 | 2 / 14 | 6 |
| Distance | 10 / 49 | 8 / 12 | 4 / 11 | 13 |
| Probability | 6 / 58 | 5 / 11 | 5 / 14 | 6 |
| Verified replay | 19 / 38 | 9 / 33 | 6 / 20 | 6 |

Verified replay uncovered 53 actual classifier mistakes in 72 queries, versus 33 for all-MUS, 38 for distance and 32 for probability. It closed much of the initial gap. All-MUS finished 3.65 points lower [−7.03, −0.52]. The comparison jointly varies teacher availability, supervision and error weighting.

### One task explains the entire lead over probability

All-MUS ended 1.04 points below probability [−3.13, 0.00]. The 23 tasks with identical query sequences tied. On seed 17003 the final queries were 62 and 40 respectively. Both selected the XOR extension at that step. All-MUS made two errors and probability made six. The policies had already diverged before that query.

Against distance, 64 of 72 individual queries matched. On the 19 tasks where all three matched, the final difference was only −1.32 points. Restricting to matching paths conditions on prior decisions. These retrospective descriptions cannot estimate a causal effect with acquisition held fixed.

### Explanations can persist through an update

On the all-MUS path the base family was rejected in 20, 21 and 23 tasks. Across the corresponding networks, counts of prime terms contradicted by known labels went from 28 to zero, nine to zero and seven to one. These overlapping terms are diagnostics, never independent samples. The family rejection remained unchanged across each fit.

## E3 · Deciding under uncertainty

Both policies saw the same 24 tasks as E2 with paired clean and one-flip histories, all features and the same posterior. Neither received the corruption index. For every candidate table, expected loss is average posterior disagreement over the 48 pool inputs. Keeping the best base table costs zero. Expansion admits the union. Acquisition or review reveals one exact answer while retaining H₀. The planner integrates both possible answers before acting and pays 0.005 risk units per intervention. It can keep the original decision.

The second policy adds up to 0.01 to each intervention score when H₀ is rejected. Expansion rewards conflicts resolved by its proposed table. Review rewards average MUS and MCS incidence. Acquisition rewards disagreement 4p(1−p) among likelihood-weighted base hypotheses achieving minimal corrections. The bonus is a fixed heuristic. Both policies train paired students for 80 steps.

| History and policy | Expand | Acquire | Review | Keep | Table error | Student error |
|---|---:|---:|---:|---:|---:|---:|
| Clean · probability | 16 | 7 | 1 | 0 | 9.64% | 9.64% |
| Clean · bonus | 16 | 7 | 1 | 0 | 9.64% | 9.64% |
| Flip · probability | 14 | 6 | 3 | 1 | 12.24% | 13.28% |
| Flip · bonus | 14 | 6 | 3 | 1 | 12.50% | 13.54% |

### Identical totals hide different decisions

The policies changed action class four times and query identity within class four more times. Only one of the eight changes altered held-out error. On noisy seed 17004, acquiring input 9 instead of 10 added one table error. Each policy spent 17 reads and located one corrupted label in three noisy reviews.

Keeping H₀ averaged 20.05% error in each condition. Both policies lost 13 and fixed 53 predictions on clean histories. On noisy histories both lost six, while probability fixed 36 and the bonus fixed 35. Paired student and table differences were both +0.13 points [0.00, +0.39].

All 40 rejected histories had multiple minimal corrections. A consistent explanation of the conflict need not identify the corrupted observation. This pilot cannot establish equivalence or rule out different ways of valuing information. It evaluates only one decision, without a subsequent opportunity to expand after review.

## Uncertainty, costs and scope

The sampling unit is a target with its split and initialization. The protocol uses 10,000 paired bootstrap draws within the four generation strata, with percentile endpoints and seed 1717. E3 averages clean and corrupted differences before resampling tasks. There is one initialization per target. The same inputs recur across tasks. Intervals describe variation under this synthetic design. They omit architecture, prior and benchmark selection uncertainty.

| All-MUS minus distance in points | Extra term | Interaction | XOR | Sensor |
|---|---:|---:|---:|---:|
| E1 clean shared rule | +0.63 | −1.88 | −7.50 | +0.63 |
| E2 cycle 3 | −1.04 | −4.17 | −14.58 | −2.08 |

These descriptive strata show concentration in XOR. They have ten or six targets each. A supplementary exact two-sided sign-flip calculation assuming exchangeable paired differences gives 0.133, 0.0156 and 1.000 for E1, E2 and E3. The E1 interval is sensitive to the inferential method. No multiplicity adjustment or confirmatory claim applies. E1 reuses previously evaluated tasks. E2 and E3 share targets and differ in the question asked.

### Local elapsed seconds

| E2 · 72 updates per arm | Neural terms | MUS/MCS | Query | Routing and fit |
|---|---:|---:|---:|---:|
| All MUS | 0.031 | 1.800 | 0.010 | 0.466 |
| Distance | 0.032 | 1.834 | 0.009 | 0.495 |
| Probability | 0.031 | 1.800 | 0.009 | 0.472 |
| Verified replay | 0.038 | 1.821 | 0.010 | 0.371 |

E2 charges both explanation passes to every arm for auditing. Some policies could omit them. E1 shared scoring took 0.091 s with archived conflicts and student fitting including checkpoint writes took 8.55 s. E3 shared planning took 0.260 s plus 0.148 s for structural scores. These partial timings exclude setup and other work such as E3 training. They support no efficiency claim.

**Bottom line.** Conflict structure can help choose a teacher compared with distance in this small clean domain. The advantage over probabilistic guidance remains unresolved. Direct use of neural decision reasons, repeated learning with noisy observations and transfer to realistic models remain untested here.
