# What should a repair preserve?

**ReasonForge LR-04 · Discussion with Professor Adnan Darwiche**

For a classifier G ∨ S and ground truth G, the complete reason at (1,1) contains both legitimate and defective behavior.

Repair ¬G ∧ S. Protect G. Leave any unverified assignment unknown.

Can this decomposition guide learning as effectively as it guides verification?

## Ten rounds, two finite tasks

![LR-04 curves](trajectory.png)

Five paired parents per task. Right panels use independently purchased labels.

## Whole-region targets and whole-region losses differ

| Ten rounds | Switch | AND–OR |
|---|---:|---:|
| Worst member per bad fragment | 77.46% | 95.70% |
| Flat BCE over the same union | 91.33% | 98.91% |
| Same count of random verified errors* | 91.45% | 99.22% |

*Exploratory control after observing the original comparison.

The union makes it possible to specify exactly what should change. Its membership did not reliably predict a better set of training points.

## A guarantee can coexist with no progress

Hard protection preserved every originally good member. In 95 of 100 rounds it accepted no movement.

Projection, soft preservation, replay and a 2% cap together reduced recurring errors from 26.2 to 3.6 on Switch, relative to flat training. But they fixed 112.0 versus 177.2 targeted errors.

The combined proposals always passed the cap. Its causal contribution to the improvement was therefore untested.

## Which labels deserve a query?

At 100 labels, contrastive coverage found 62.2 versus 29.2 failures under complete coverage on Switch, and 46.8 versus 3.8 on AND–OR.

Across five budgets, relative to Hamming diversity, contrastive acquisition gained 0.26 points on Switch and lost 1.51 on AND–OR.

A minimal reversal tells us where the decision can change. The correct answer still requires a separate source of evidence.

## Question for discussion

What properties of overlapping prime cubes would let us bound the amount of **stable correction** attainable while preserving a specified good region?

An explanation certifies the original behavior. An independent label permits diagnosis. Neither guarantees that a given update direction can implement the desired edit.

No progression screen passed. The evidence supports using the regions as auditable specifications. The learning advantage remains unresolved.
