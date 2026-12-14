# From formal reasons to neural mechanism repair

**ReasonForge LR-05 · Discussion with Professor Adnan Darwiche**

Can an explanation tell us which part of a network to change?

Sixteen synthetic classifiers. Exhaustive internal interventions. Three small CNN probes.

The most informative example was a repair that single-neuron screening would have missed.

## An attainable edit can be missed by every singleton

Switch network 10108. Enumerate all 512 assignments at two fixed training tags.

| Last-hidden edit | Original errors fixed | Correct decisions lost |
|---|---:|---:|
| Silence 0 | 2 | 3 |
| Silence 9 | 3 | 4 |
| Silence both | 3 | 0 |

The output weights had opposite signs. Their contributions add in the logit. The thresholded damage counts need not add.

## The complete finite frontier

![Frontiers](frontier.png)

Every parent admitted a zero-damage repair in this family. Fourteen of those selected edits broke a correct withheld decision.

## How much did the explanations contribute?

On 14 of 16 parents, a joint edit fixed a target error without protected damage where no single cut did. This is a post hoc check.

Exhaustive search used independent truth. The explanations identified the subsets to audit.

Four units selected by bad-to-good gradient ratio shared most of their membership with ordinary gradient selection. They lost 8.01 and 6.37 points to full tuning.

## Minimality depends on the comparison

All minimal witnesses beat the same number of random errors by 1.03 points on Switch and 0.12 on AND–OR.

At 16 examples, the Switch contrast was +2.91 against label-and-size matching, +0.07 against uniform errors and −1.46 against diversity.

CNN probes offered little consistent evidence. Two Waterbirds checkpoints yielded no eligible repair witnesses.

## A question for discussion

Can the overlap structure of sufficient regions identify a small set of **jointly feasible internal edits** without enumerating all neuronal subsets?

For a fixed linear head, every active hidden unit contributes a signed term to each logit. One edit can offset the collateral damage of another.

Any proposed shortcut to the search would need to outperform direct use of those signed contributions and independently verified labels.
