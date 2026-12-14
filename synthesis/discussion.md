# From a reason for a decision to a constraint on an edit

**ReasonForge · Discussion with Professor Adnan Darwiche · 13 December 2026**

We know how to describe a classifier decision on a finite cube. Can that description help choose changes to the classifier?

![Complete feedback relative to two controls](performance.png)

Below one favors complete feedback. Submitting fewer constraints helped. Submitting just the violated inequality was faster still.

## 1 · Can a complete reason compress a repair specification?

At a new violation we compute the union of all prime sufficient cubes under the candidate. We submit mandatory rows inside that region.

**The missing guarantee** concerns how every allowed edit behaves on the region. Prediction stability of the candidate alone cannot justify dropping a row.

Can a circuit encode a region's worst signed margin as a function of the intervention bits more cheaply than its constituent inequalities? Which properties of the hidden representation would make that possible?

## 2 · Which information in the prime forms have we missed?

Only **3 of 33** complete-feedback events had multiple sufficient terms. The first-term and full-union policies proposed the same sequence of edits in every request.

The dual clauses identify minimal ways out of the stable region. Sending their endpoints did not reduce calls over point feedback.

Is overlap among terms useful for distinguishing several mechanisms that realize one decision? What observable feature of the prime forms would predict useful distinctions before fitting another network?

## 3 · Can logical structure guide joint interventions?

On parent 10108, the verified witness excluded 31,620 of 34,960 masks. The rest of its reason excluded 1,236 additional masks. Both searches proposed the same next solution.

On 10109 the richer block removed the final 208 candidates. A simple one-bit neighborhood reached the same conclusion in the same number of calls.

**Which exclusions matter?** Can the reason expose conflicts among low-cost edits before the next optimization step, at lower cost than ranking those edits directly?

## 4 · What should minimality mean for model changes?

|10108 · target row 165|Count|
|---|---:|
|Feasible edits preserving all original correct rows|836|
|Inclusion-minimal edits|34|
|Minimum-size edits|1|
|Universally necessary cuts|0|

The shortest edit cuts units 0 and 9. Each singleton damages prior decisions. Larger incomparable repairs can avoid either unit.

Can we describe these alternatives compactly while respecting the distinction between setting all other edits to zero and allowing arbitrary additional edits?

## 5 · Can probabilistic circuits prioritize changes under partial supervision?

A circuit could weight the union of overlapping regions without counting intersections twice. Its mass alone does not determine whether a prediction ought to change.

Which independent supervision would suffice to bound the harm of an edit when labels are unavailable over part of a region? How should that bound respond to a change of distribution?

**Disposition.** The finite solver passed. The explanation-specific comparison failed. Later stages remain inactive. The open question is when logical information changes the learning decision.
