# What should an explanation refute?

**ReasonForge · Questions for Professor Adnan Darwiche · 14 December 2026**

One classifier may fit the data while an entire symbolic family is already impossible.

We studied three separate steps. Which observations expose the inconsistency? Which new hypotheses can explain it? How faithfully can a neural learner implement the selected hypothesis?

All results are synthetic. The question is where the logical structure adds value beyond ordinary search.

## Counting failures changes the conclusion

|LR-12 audit|Entropy|Combined formal|
|---|---:|---:|
|Refuted original primes|153|187|
|Distinct original failure witnesses|125|127|
|Signed connected error components reached|83|84|
|Original errors covered without duplication|331|364|

The larger count mainly reflects how witnesses intersect logical regions. The covered error union also grew.

Should a diagnosis prioritize distinct witnesses, error probability mass or a compact explanation of a shared defect?

## Discovering that the family is wrong

![Rejection](rejection.png)

Hybrid detected 62/80 versus 50 for closed entropy. A low-error committee detected 73 and broader predictive entropy detected 77.

## When the learner has already fixed the witness

The final neural classifier can interpolate observations that contradict every starting hypothesis. Only 13 of 62 rejected hybrid cases added novel candidates by editing its prime conditions.

In a 32-candidate prefix, prediction distance found 48 consistent solutions and prioritizing edits found 47.

**Question.** Would explaining the symbolic inconsistency yield more useful proposals than explaining the final neural decision?

## Compilation and truth have different guarantees

Outside the starting family, full retraining had 11.17% held-out error, direct compilation 8.05%, and symbolic agreement with a neural fallback 7.50%.

The compiler exactly reproduced every selected specification. Four unresolved hybrid specifications together violated five known labels. Stronger structural assumptions also favored the symbolic approaches.

**Question.** What should be preserved, or left explicitly unknown, when several new mechanisms explain the same refutation?
