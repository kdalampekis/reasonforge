# When does a formal explanation change learning?

**ReasonForge · LR-03 · Discussion with Professor Adnan Darwiche**

A complete reason describes the current classifier. Its value for learning depends on which decisions the objective rewards and which evidence reaches the next update.

Three checks mattered most. Does grouping survive the loss? Does refreshing explanations help with the same optimizer schedule? Which inputs disappear when we demand a universally valid term?

## A partition can disappear or survive

For a fixed mixture of group means, collect each input's coefficients across all occurrences. The result is an ordinary weighted loss with the same gradient. Numerical differences were below 4 × 10⁻¹¹ on 48 parent networks.

LR-02 preservation used the **mean of group maxima**. Pairing hinge losses (4,3) and (2,1) gives 3. Pairing (4,1) and (3,2) gives 3.5.

Changing the partition altered gradients in all 48 parents. Whether that matters for accuracy is a separate empirical question.

## Five rounds changed both learning and forgetting

![Trajectory and recurring errors](trajectory.png)

Verified errors reached 82.30%, static replay 82.82% and reason ranking 80.45%. The reason policy corrected more decisions and also lost more previous corrections.

## A control that changed the interpretation

| Same 16 development parents | Shift accuracy |
|---|---:|
| Fixed stream, continuous Adam | 79.12% |
| Same stream, optimizer reset every 30 steps | 84.79% |
| Current errors, frozen reasons | 85.03% |
| Current errors, recomputed reasons | 84.18% |
| Current verified errors alone | 86.16% |

All used 150 steps and 320 slots. The 5.67-point reset effect exceeded the effect of refreshing explanations on this subset.

## What can a legitimate region teach?

Every member of a universally validated sufficient term has the correct teacher decision. Its union contains **zero teacher errors**.

Students trained with these properties gained 5.05 points over labels in development and 0.37 on new majority and parity tasks.

With BCE fixed, uniform sampling of the same number of rows beat training on that union by 4.90 points on new tasks. The difference was concentrated on parity. Coverage and error exposure changed together.

## The question for discussion

Can a formal description identify which truths should be preserved while deliberately seeking counterexamples **outside** those regions?

For verified errors from a correct anchor, breaking the complete reason is automatic. Counting broken clauses changes the ranking, yet our ranking increased recurrence.

A useful theory would distinguish the information required to certify the old decision from the information needed to teach a better one. Neither registered practical screen passed.
