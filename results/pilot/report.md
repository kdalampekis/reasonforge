# ReasonForge • first development pilot

Frozen at `df79542eab8ed25050268f8dc886c457eae8ce2a`. [Protocol](../../docs/decisions/001-pilot.md) · [Run manifest](manifest.json) · [Full metrics and SHA-256 hashes](rows.jsonl) · [Discovery](discovery.md)

## Findings

On planted D0, witness CE refuted 5/5 selected reasons. 5 candidates introduced new failing development sources. Consistency passed on 2/3 eligible planted D1 parents. 2 additional D1 seeds lacked valid transplants. The estimates below condition on eligibility.

Clean D1 parents yielding edited errors numbered 1/5. A confirmed error on an edit need not indicate a planted shortcut. See [discovery](discovery.md) for the exact feature sets.

## Paired comparisons

I0 frozen, I1 continued training, I2 random feasible edits, I3 witness CE, I4 targeted flips, I5 gradient penalty, I6 logit consistency. Percentages are development accuracy. Each row compares only with its own parents. SD and 95% percentile intervals describe paired independent-shift differences in percentage points over seeds (10,000 draws with replacement, fixed split). Singletons have no uncertainty estimate. Small exploratory samples, no population or final-test inference.

![Paired changes](changes.png)

|Task|Arm|n|IID|Independent|Reverse|Worst group|Δ independent ± SD [CI]|Refuted|Accepted|
|---|---|---:|---:|---:|---:|---:|---:|---|---|
|D0 planted|I0|5|99.86|83.25|37.86|77.05|—|0|0|
|D0 planted|I1|5|99.86|83.27|38.66|77.57|+0.02 ± 0.32 [-0.23, +0.27]|0|0|
|D0 planted|I2|5|98.44|81.20|50.80|62.26|-2.05 ± 2.26 [-3.77, -0.12]|5|0|
|D0 planted|I3|5|97.70|81.05|53.54|60.00|-2.20 ± 1.62 [-3.41, -0.91]|5|0|
|D0 planted|I4|5|99.86|83.21|35.59|77.47|-0.04 ± 0.78 [-0.62, +0.55]|2|0|
|D0 planted|I5|5|99.88|83.82|41.47|78.36|+0.57 ± 0.20 [+0.41, +0.73]|2|2|
|D0 planted|I6|5|92.00|78.24|57.10|58.07|-5.01 ± 7.44 [-10.23, +1.26]|4|1|
|D0 clean|I0|5|100.00|100.00|100.00|100.00|—|0|0|
|D1 planted|I0|5|91.64|78.75|45.17|72.23|—|0|0|
|D1 planted|I1|3|89.37|82.47|55.98|73.47|+3.00 ± 2.17 [+1.65, +5.50]|0|0|
|D1 planted|I2|3|97.37|80.73|49.00|67.65|+1.27 ± 3.35 [-2.45, +4.05]|3|0|
|D1 planted|I3|3|97.17|82.13|53.90|69.53|+2.67 ± 2.74 [-0.45, +4.70]|3|0|
|D1 planted|I4|3|95.77|82.38|46.00|74.88|+2.92 ± 1.00 [+1.95, +3.95]|3|1|
|D1 planted|I5|3|89.00|82.82|58.97|73.82|+3.35 ± 2.70 [+1.10, +6.35]|0|0|
|D1 planted|I6|3|96.70|85.43|59.75|78.97|+5.97 ± 0.60 [+5.50, +6.65]|3|2|
|D1 clean|I0|5|88.82|88.18|87.93|76.07|—|0|0|
|D1 clean|I1|1|90.60|89.75|89.00|79.39|+0.65|0|0|
|D1 clean|I2|1|91.00|90.10|89.00|79.86|+1.00|1|1|
|D1 clean|I3|1|91.00|90.10|89.00|79.86|+1.00|1|1|
|D1 clean|I4|1|90.80|90.15|89.00|80.14|+1.05|1|1|
|D1 clean|I5|1|90.80|89.75|89.00|79.39|+0.65|1|1|
|D1 clean|I6|1|90.80|89.85|89.00|79.63|+0.75|1|1|
## Verification and replay

All 74 saved checkpoints reloaded and replayed. Finite target status counts {'PROVED': 39, 'REFUTED': 35}. The original claim is sufficiency, so REFUTED breaks it. Identity preprocessing, dyadic weights and biases in units of 1/256, exact checked int64 accumulation and first-class ties. 439 PyTorch versus dyadic disagreements across all checkpoint–assignment pairs. No float proof claimed.

D0 covers all 4,096 inputs. D1 covers the 9,600 feasible images only. Separate D1 full binary box Z3 results {'REFUTED': 27, 'UNKNOWN': 7} with 500 ms solver limits. UNKNOWN stays unresolved. Finite calls including extraction and deletion rechecks {'PROVED': 8217, 'REFUTED': 3790}. Summed trial wall time 29.3 s on CPU. No paid calls.

![Actual edited example](edit.png)

Orange marks the fixed literals on the left and changed pixels on the other panels. [Witness lineage](examples.json) · [Artifact hashes](hashes.json). Local full traces are under `artifacts/pilot_v1/<run>/`. Per-arm JSON includes curves and replays. Prediction drift, group counts, precision, recall and newly failing source IDs are in rows.jsonl.

## Redundant cues

The [F2 follow-up](../../docs/decisions/002-redundancy.md) refuted 5/5 selected reasons. Both codes still had paired dependence witnesses on 5/5 repaired checkpoints. Joint overlap went from 50/50 to 49/50 audit reasons. Overlap alone cannot establish migration. [Seed results](../f2.log).

## Constrained last-layer follow-up

See the [I12 protocol](../../docs/decisions/003-head.md), [solver results](../head.log) and [exact update vectors, constraints and query traces](../head). Head optimization uses a separate compute budget.

## Next questions

Does balancing witness labels reduce the new D0 failures? How much of the D1 effect survives multiple deletion orders and new source splits? Can a constrained head update retain all previously stable sources? Compare oracle and random masks for I5 before attributing its results to localization.

## Seed results

Accuracies in percent. Corrected counts refer to the training witnesses. New counts measure previously robust development sources that now fail. IDs are checkpoint hash prefixes.

|Task|Seed|Arm|IID|Independent|Reverse|Worst|Corrected|New|Finite|Decision|ID|
|---|---|---|---|---|---|---|---|---|---|---|---|
|D0 clean|11|I0|100.00|100.00|100.00|100.00|0/0|0|PROVED|BASELINE|63e7d70689f0|
|D0 clean|23|I0|100.00|100.00|100.00|100.00|0/0|0|PROVED|BASELINE|52f402f6599f|
|D0 clean|37|I0|100.00|100.00|100.00|100.00|0/0|0|PROVED|BASELINE|4c15ce60c322|
|D0 clean|53|I0|100.00|100.00|100.00|100.00|0/0|0|PROVED|BASELINE|184202d9a363|
|D0 clean|71|I0|100.00|100.00|100.00|100.00|0/0|0|PROVED|BASELINE|f3202f103efb|
|D0 planted|11|I0|99.80|82.80|37.10|75.09|0/8|0|PROVED|BASELINE|d34a1a9e1fa2|
|D0 planted|11|I1|99.80|82.50|35.35|78.56|0/8|1|PROVED|REJECTED|3bec79df3128|
|D0 planted|11|I2|92.60|77.80|60.40|51.10|6/8|5|REFUTED|REJECTED|84e4a158c832|
|D0 planted|11|I3|92.40|78.70|63.70|53.07|7/8|5|REFUTED|REJECTED|4c7377dcc56a|
|D0 planted|11|I4|99.80|83.60|34.80|77.52|0/8|1|PROVED|REJECTED|d79878b1e1ab|
|D0 planted|11|I5|99.80|83.35|39.95|79.03|0/8|0|PROVED|REJECTED|3f786973d7f4|
|D0 planted|11|I6|96.30|79.75|54.35|70.07|0/8|0|REFUTED|REJECTED|0be45e54a21a|
|D0 planted|23|I0|99.90|88.75|46.40|86.49|0/4|0|PROVED|BASELINE|c781fc88ea5e|
|D0 planted|23|I1|99.90|89.10|49.25|87.64|0/4|0|PROVED|REJECTED|a062aa349048|
|D0 planted|23|I2|99.80|86.95|60.15|76.64|4/4|2|REFUTED|REJECTED|47234a6901b0|
|D0 planted|23|I3|100.00|87.40|62.90|76.53|4/4|2|REFUTED|REJECTED|89af4f4c518a|
|D0 planted|23|I4|99.90|88.50|46.55|86.15|0/4|0|PROVED|REJECTED|2086ee92025e|
|D0 planted|23|I5|99.90|89.60|53.15|87.87|1/4|0|REFUTED|ACCEPTED|2bcaa8b7461b|
|D0 planted|23|I6|100.00|95.00|82.45|93.13|4/4|0|REFUTED|ACCEPTED|40a69b3d90ab|
|D0 planted|37|I0|99.90|85.50|38.15|77.55|0/7|0|PROVED|BASELINE|da2643d92afa|
|D0 planted|37|I1|99.90|85.85|41.00|77.43|0/7|0|PROVED|REJECTED|8b46c48ea4f9|
|D0 planted|37|I2|99.90|83.45|42.85|71.61|6/7|2|REFUTED|REJECTED|33283672a5e0|
|D0 planted|37|I3|99.90|83.15|46.20|64.84|7/7|2|REFUTED|REJECTED|4042ff076a9b|
|D0 planted|37|I4|99.90|85.30|36.45|76.52|0/7|2|PROVED|REJECTED|3122b9b9b1e7|
|D0 planted|37|I5|100.00|86.05|43.10|78.35|0/7|0|PROVED|REJECTED|51e2161ecc8d|
|D0 planted|37|I6|80.60|72.05|50.80|42.29|7/7|2|REFUTED|REJECTED|8432c631b35d|
|D0 planted|53|I0|100.00|79.40|27.80|74.72|0/12|0|PROVED|BASELINE|08a484339dc2|
|D0 planted|53|I1|100.00|79.35|28.85|74.83|0/12|0|PROVED|REJECTED|3695d29566fe|
|D0 planted|53|I2|100.00|80.70|47.40|60.07|9/12|1|REFUTED|REJECTED|417c4c521e75|
|D0 planted|53|I3|97.60|79.45|53.95|56.60|12/12|1|REFUTED|REJECTED|cbd8a3ce7cfd|
|D0 planted|53|I4|100.00|80.00|26.85|73.83|0/12|1|REFUTED|REJECTED|64408b6c6647|
|D0 planted|53|I5|100.00|79.70|28.85|75.62|0/12|0|PROVED|REJECTED|e7b0906f4cf7|
|D0 planted|53|I6|93.50|74.00|50.30|49.27|0/12|4|PROVED|REJECTED|befb19970ed5|
|D0 planted|71|I0|99.70|79.80|39.85|71.41|0/5|0|PROVED|BASELINE|d9809ef9689e|
|D0 planted|71|I1|99.70|79.55|38.85|69.36|0/5|0|PROVED|REJECTED|7ab907104131|
|D0 planted|71|I2|99.90|77.10|43.20|51.87|1/5|5|REFUTED|REJECTED|9dda4f82dc83|
|D0 planted|71|I3|98.60|76.55|40.95|48.95|5/5|7|REFUTED|REJECTED|718703206559|
|D0 planted|71|I4|99.70|78.65|33.30|73.35|0/5|3|REFUTED|REJECTED|794ed61ebe6c|
|D0 planted|71|I5|99.70|80.40|42.30|70.96|0/5|0|REFUTED|ACCEPTED|ee3cccce26df|
|D0 planted|71|I6|89.60|70.40|47.60|35.60|5/5|7|REFUTED|REJECTED|f661f2299a25|
|D1 clean|11|I0|86.40|87.20|86.15|70.34|0/0|0|PROVED|BASELINE|f6a12ae1ed79|
|D1 clean|23|I0|91.10|91.65|92.60|82.14|0/0|0|PROVED|BASELINE|f870627bb636|
|D1 clean|37|I0|87.90|86.60|86.55|73.13|0/0|0|PROVED|BASELINE|ccb8bd4ce9ea|
|D1 clean|53|I0|88.40|86.35|85.35|77.36|0/0|0|PROVED|BASELINE|d954fa165613|
|D1 clean|71|I0|90.30|89.10|89.00|77.40|0/14|0|PROVED|BASELINE|285b3f9efa75|
|D1 clean|71|I1|90.60|89.75|89.00|79.39|0/14|0|PROVED|REJECTED|c59a264bb604|
|D1 clean|71|I2|91.00|90.10|89.00|79.86|14/14|0|REFUTED|ACCEPTED|f1484ccbb08e|
|D1 clean|71|I3|91.00|90.10|89.00|79.86|14/14|0|REFUTED|ACCEPTED|d92efaef307e|
|D1 clean|71|I4|90.80|90.15|89.00|80.14|14/14|0|REFUTED|ACCEPTED|34cb4fbf8f8e|
|D1 clean|71|I5|90.80|89.75|89.00|79.39|13/14|0|REFUTED|ACCEPTED|ff3ffa58b79a|
|D1 clean|71|I6|90.80|89.85|89.00|79.63|14/14|0|REFUTED|ACCEPTED|b884a1c0dc63|
|D1 planted|11|I0|90.10|83.30|65.95|76.53|0/8|0|PROVED|BASELINE|09656e9b7bfd|
|D1 planted|11|I1|90.40|84.95|72.15|76.42|0/8|0|PROVED|REJECTED|e3b01ebd6c29|
|D1 planted|11|I2|98.10|85.50|56.20|79.37|8/8|3|REFUTED|REJECTED|7eaae06393c0|
|D1 planted|11|I3|98.30|87.05|62.55|83.20|8/8|3|REFUTED|REJECTED|034136ef68a2|
|D1 planted|11|I4|94.90|85.25|53.70|83.43|8/8|3|REFUTED|REJECTED|c6da98113559|
|D1 planted|11|I5|90.60|84.40|73.40|76.53|0/8|0|PROVED|REJECTED|f07b9c9adfa6|
|D1 planted|11|I6|98.90|88.80|73.75|86.73|8/8|1|REFUTED|REJECTED|fd7c095717a2|
|D1 planted|23|I0|94.60|81.30|56.55|77.36|0/0|0|PROVED|BASELINE|996fe6627ca7|
|D1 planted|37|I0|90.60|69.10|9.60|63.92|0/31|0|PROVED|BASELINE|873c72c8ae63|
|D1 planted|37|I1|87.00|74.60|20.65|67.41|0/31|0|PROVED|REJECTED|d4483c1eba41|
|D1 planted|37|I2|95.60|66.65|25.85|35.17|31/31|0|REFUTED|REJECTED|5fe206ff5af3|
|D1 planted|37|I3|95.90|68.65|29.40|37.46|31/31|0|REFUTED|REJECTED|eeea49107a92|
|D1 planted|37|I4|95.00|71.95|13.80|58.30|1/31|0|REFUTED|ACCEPTED|7c2e8871cc4e|
|D1 planted|37|I5|86.20|75.45|22.05|67.41|0/31|0|PROVED|REJECTED|44183bc50f05|
|D1 planted|37|I6|95.80|75.75|24.75|65.98|19/31|0|REFUTED|ACCEPTED|a33dc43f456e|
|D1 planted|53|I0|92.00|74.05|31.95|65.21|0/0|0|PROVED|BASELINE|390ee7d88342|
|D1 planted|71|I0|90.90|86.00|61.80|78.10|0/16|0|PROVED|BASELINE|d94f2deffa52|
|D1 planted|71|I1|90.70|87.85|75.15|76.58|0/16|0|PROVED|REJECTED|a5b61270050e|
|D1 planted|71|I2|98.40|90.05|64.95|88.41|16/16|2|REFUTED|REJECTED|280ee61de1d6|
|D1 planted|71|I3|97.30|90.70|69.75|87.94|16/16|1|REFUTED|REJECTED|bfbd568d5b62|
|D1 planted|71|I4|97.40|89.95|70.50|82.90|16/16|1|REFUTED|REJECTED|e27bef806603|
|D1 planted|71|I5|90.20|88.60|81.45|77.52|0/16|0|PROVED|REJECTED|c05c8964034d|
|D1 planted|71|I6|95.40|91.75|80.75|84.19|16/16|0|REFUTED|ACCEPTED|d8b062637306|
