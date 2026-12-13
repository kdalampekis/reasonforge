# Counterexample discovery | checkpoint replay

This package checks the paper's synthetic discovery comparisons from saved parents. It needs Python and NumPy only. Tested locally with CPython 3.12.12 and NumPy 2.5.5. No project installation, training, network, token, external data, model download or unpickling is required. Use an environment with the pinned version. Run inside an extracted, writable copy.

```sh
shasum -a 256 -c SHA256SUMS
python -I replay.py
shasum -a 256 -c SHA256SUMS
```

On Linux, sha256sum can replace shasum -a 256. Leave assertions enabled. Look for “PASS: 40 networks, 640 slots, 5 contrasts”. Four derived CSVs are rewritten only after the comparisons pass. The second checksum pass detects changes in their serialized values. Versions outside the tested environment can affect random streams and final decimal digits. An archive hash protects against accidental changes, without authenticating the author.

## What to inspect

* protocol.md is the original local study specification, including the second primary endpoint. origins.json records SHA-256 values checked against the study manifest during extraction. It identifies the 20 original input bundles and 40 parent checkpoints. Their container files are unnecessary for replay.
* parents.npz contains losslessly exported float32 parameters keyed by seed/architecture/layer.parameter and original train, perm, eligible and centers arrays keyed by seed/name. Model columns index raw bit positions through perm. Every input integer encodes all 14 bits, least significant first. Source ID is the low byte. The stored draws and anchors act as checks. The program reconstructs them before computing results.
* anchors.csv holds the original 640 draws and expectations. The column source is the entire input. minimal and matched are edited input integers, blank for no flip. A hit requires a decision change and equal low bytes. The fresh audit.csv gives the same fields with exact rational expected and reference probabilities, plus sampled size (zero for no flip), whether the matched mask was minimal and whether both picks were identical.
* sizes.csv has three rows per slot. F and M count flips and minima, valid_F and valid_M count source-preserving subsets of each family. weight is M divided by the number of minima across sizes, zero for an empty slot. gap is the exact contribution to m − r. For Table 4 sum gap by architecture and size, divide by 20, and count rows with 0 < M < F. For Table 5 filter deep, 101, 15308. These diagnostics were added for interpretation after the study.
* seeds.csv supplies Figure 1 and Tables 2–3. Subtract reference from expected per row. Sum each column within architecture for total counts. The program prints these totals and, per size, the anchor counts with positive weight, mixed membership and the contribution per 16 slots.
* reported.csv contains the archived contrasts. statistics.csv gives the recomputed rational mean, decimal mean, percentile endpoints, raw two-sided sign probabilities and Holm values where applicable. The minimal_hit contrast subtracts matched_hit. Blank Holm cells denote secondary results. Decimal comparisons use absolute tolerance 1e-12. Seeds carry all their repeated slots together.
* family.csv extracts the two deeper replay-arm accuracy columns as long records. The shift endpoint uses integer correct counts recovered by multiplying by 816 and rounding. This reproduces the second primary contrast and Holm family at table level only. No repair execution or evaluation data are required. The external studies are contextual evidence outside the scope of this replay.

## Independent implementation, shared evidence

The verifier regenerates the task allocation, permutation and training sample IDs. It uses archived weights, a bounded integer forward pass and exhaustive proper submask traversal. Draw order follows lexicographic combinations in model coordinates, increasing by size. After shuffling common-correct aligned rows with seed + 310, retain the first 16 distinct source identities. Reset generators per architecture. Permute minima with seed + 510 and choose from same-size flips with seed + 710. Identity is tested after nomination. No successful candidate is required to enter the denominator.

Sign sums use integer common denominators and all sign patterns after removing zeros. The archived implementation used floating-point sums and a 1e-10 tail tolerance. The resulting tail probabilities agree. Bootstrap percentiles use 50,000 resamples of 20 blocks with a fresh generator seeded at 390 for each contrast.

The independent code shares the task definition, original parents, seed conventions and NumPy random number implementation. It cannot certify how training was conducted, eliminate shared specification errors or stand in for replication by a separate group. The paper describes training for context. This package deliberately starts at the checkpoint boundary.
