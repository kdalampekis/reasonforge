# The 2,515 missed preferences

[Complete audit](slots.csv) · rows are training slots, never independent observations. The diagnostics use the same label authority as LR-01. All 2,048 parents' anchor decisions (32 networks × 64) were correct. Keep the original tag fixed. Use x for the anchor and z for a possible destination. R(z) is membership in the complete reason. For same-core slots the rule asks for ¬R(z), for changed-label slots it asks for R(z). The target label is always fixed by the slot.

| First set containing a preferred witness | Same target, exit | Changed target, stay | Total | Already had an actual error in original menu |
|---|---:|---:|---:|---:|
| Original fixed-size menu | 1,235 | 346 | 1,581 | 1,519 |
| Any nuisance value at fixed core | 288 | 242 | 530 | 136 |
| Any core with required label | 525 | 801 | 1,326 | 369 |
| Only if label constraint removed | 0 | 659 | 659 | 362 |
| No witness even on full cube | 0 | 0 | 0 | 0 |

The last four rows partition the failures. The original pool exhausts every permitted fixed-size nuisance mask. Zero missing authorized candidates, search misses, miscomputed memberships, timeouts or UNKNOWN. The first relaxation includes zero nuisance changes. The next changes source identity and is meaningful only under a label-based intervention contract. Relaxation order is declared, not a unique causal decomposition. For the 659 cases staying inside implies the old label throughout the fixed tag domain. A label-respecting witness to that preference is impossible there even though a different rule can reveal an error. Column free counts unrestricted witnesses as logical diagnostics only.

**Representative checks.** All examples below are seed 4701, task 0, low-byte codes with tag unchanged. At slot 17, anchor 8 and donor 158, destination 14 stays inside with the requested label after lifting size. At slot 3, anchor 1 and donor 151, code 3 works only after changing donor core. Slot 19 from 153 to donor 157 has 32 unrestricted inside destinations and zero with the new label. A true error already exists in its original menu. Slot 0 from 160 needs a different same-label source to exit, e.g. 17. Reconstruct all destinations by XOR offsets and the archived parent table. The integer witness column is the first feasible low byte in its layer.

**Mismatch of goals.** 867 failures already offered actual errors. First-error selection differed from complete on 570 failed slots. Conversely, 62 available exits had no actual reversal anywhere on that menu. The policies one, two, union and necessary differed from complete on 177, 119, 124 and zero failed slots. Richer logical data cannot eliminate a conflict between a preference and truth.

**What the representation loses.** For each anchor compare every assignment with the complete formula. Keeping one term drops 63,208 congruent assignments in 1,677 anchors. Two drop 40,782 in 1,350. Conjoining all union features drops 99,126 in 1,677. These are anchor-assignment pairs, not distinct inputs. All 10,362 terms and all 14,626 clauses represent exactly the same congruence predicates. Across the 524,288 pairs, 140,042 assignments leave the complete reason without changing prediction. Minimal clause violations specify actual Boolean flips only when exactly their coordinates change. A verified point records a decision, not the region, the alternative paths or semantic truth. A batch of points carries none of these relationships explicitly unless the loss uses them.
