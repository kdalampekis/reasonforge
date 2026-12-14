# Can a network learn from its own reasons?

**ReasonForge · LR-18 · Discussion for Professor Adnan Darwiche**

Twelve paired classifier heads. Five rounds. Two primary benchmarks. Eight registered comparisons.

**No comparison passed the two-point superiority criterion.** The main scientific distinction is between exact knowledge of a model's behavior on specified edits and evidence that these edits represent the real weakness.

## Identical changes can have opposite value

![Two Pet outcomes](examples.png)

Top row corrects the double edit. Bottom row introduces an error. Both models move from an empty sufficient mask to alternative supports {left} and {right}. Each requires both edits for a contrast.

## Do benefits accumulate?

![Five updates](curves.png)

Pet fresh feedback gained 0.53 points. Waterbirds worst-group accuracy lost 0.95 points even as overall accuracy rose. All measurements use round five as the final endpoint.

## Which information changed the outcome?

| Method | Birds overall | Birds worst |
|---|---:|---:|
| Parent | 74.72% | 31.43% |
| Fresh reasons | 75.10% | 30.48% |
| Direct semantic feedback | 75.02% | 30.71% |
| Privileged group balancing | 76.72% | 45.95% |
| Privileged Group DRO | 71.11% | 48.27% |

True group labels changed the problem. A finite frame certificate cannot substitute for evidence of robustness to the actual background.

## A question for formal XAI

**What information would justify the choice of intervention domain before using a complete reason to change the classifier?**

- LR-16 exposed the distinction between a family conflict and a reason for an individual decision.
- LR-17 isolated the weight update from teacher selection.
- LR-18 found that precise local verification can coexist with a deteriorating real group minimum.

The campaign is closed. The appropriate claim concerns finite verification and the limits of its use in learning.
