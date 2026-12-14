# Can a decision teach the network that made it?

**ReasonForge • LR-01 • Research discussion**

A network that relies on snow may predict wolf when the animal changes. Independent labels let us turn that persistence into a corrective example.

**Question**  Does knowing every sufficient explanation produce more useful supervision than knowing two?

## From one decision to a region

**Established foundation**  A sufficient reason is a matching prime implicant. The complete reason is their disjunction. Its prime clauses give necessary reasons.

For a binary edit E, staying in the region means some sufficient term survives. Leaving it can still preserve the prediction.

**Learning intervention**  Hold an alternative term fixed while replacing the core with an oppositely labeled training donor. The initial prediction is then guaranteed wrong.

Darwiche and Hirth, JLLI 2023 · Darwiche and Ji, AAAI 2022

## One real example from the pilot

| Seed 4701, task 1 | Observation |
|---|---|
| Parent decision | Input 1177, predicted 0, four sufficient reasons |
| Donor label | 1, independently verified |
| Complete policy | Edit 130 preserves term 116, revealing a wrong 0 |
| Union policy | Edit 34 already gives the correct 1 |
| After complete-policy training | A core-only reason suffices for the original decision |

The entire corrective batch was used. A single example's causal effect is unknown.

## One controlled learning comparison

**32 frozen MLPs** across four shortcut rules and eight seed blocks. Each has 15 retraining arms.

**128 corrective slots** with shared donors, permissions, labels and paired optimization budgets. Alternatives include exhaustive error mining and maximum-loss sampling.

**512 withheld inputs** per parent over new serial tags. All core patterns were seen. No learning from evaluation labels.

## The incremental effects are small

![Paired changes](tables/effects.png)

The complete policy beat union in every block. None of the four contrasts reached the two-point screen.

## Full structure versus two terms

| Interaction tasks | Shift accuracy |
|---|---:|
| Parent | 76.774% |
| Random valid augmentation | 89.087% |
| Feature union | 89.494% |
| Maximum loss | 90.397% |
| Two sufficient reasons | 90.454% |
| Complete reason | 90.470% |

**Complete minus two**  +0.016 pp, paired interval [−0.260, +0.358].

## More terms rarely changed the chosen edit

Across all tasks, only **326 of 4,096** slots differed between two and all sufficient reasons. Only **38** differed between complete and necessary guidance.

A small menu often gave no preferred intervention. Grouping and region size changed together. Donor supervision itself was strong.

**Open question**  When do additional terms yield distinct, feasible supervision that transfers beyond familiar core patterns?

Exploratory findings only · No general superiority or external validation claim.
