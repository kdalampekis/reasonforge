# Decision 043A · Reproduce the analysis without further training

[Registration](decisions/043-conditional-utility.md) · [Scientific report](../results/interaction/report.md) · [Decision](../results/interaction/decision.json)

Authorization covered Stage A only and is exhausted. No more fitting is required for verification. The protocol was committed in 6e92847. Before training, 05a926e pinned the plan and code, the selector and development hashes, all 216 jobs and the preflight for all 96 factorial cells. Commit f422004 preserved completed fit hashes and documented the scoring correction before evaluation replay.

## Data flow

1. The planner verifies Decision 042's development manifest, then replays the local masked neighborhoods, independent truth and subset checks. It reconstructs the verified proposals and checks the ordered sample against a second enumeration. The only model inputs come from development seeds 201–212. The archived development logs include old scores. Sampling consumes candidate metadata and random keys only.
2. [Plan](../results/interaction/plan.json) stores the environment, original-coordinate masks, classes, candidate rows (anchor, edit, minimality), sampled IDs and independent uniform keys. IDs are zero-based in verified pool order. Increasing keys with ID tie breaks implement the permutation, uniform triple and filler draws. A1 lists x, y and R. A2 lists repeat, new, mate and six fillers. Eligible triple counts ranged from 34 to 1,271. All 24 parents were supported. No exclusions.
3. The guarded fit script reserves the entire budget on disk and refuses a repeat. Every job uses the frozen parent, replay and canonical candidate order. A1 calls the Decision 042 repair routine. A2 computes each selected example gradient in model precision and combines them in float64 before casting back. Maximum initial coordinate discrepancy against the ordinary mean was 2.3842e−7, below 1e−6. Both arms compute the same diagnostics, only the projected arm can apply the change.
4. [Fit manifest](../results/interaction/fits.json) covers 745 local files, including the reservation, 216 selected sets, 216 traces, 216 child checkpoints and 96 direction archives. In each directions.npz the vectors array is indexed by step, then added gradient, mate gradient, raw sum or projection candidate after rescaling, then flattened parameter coordinate. All remain local under artifacts/interaction_043a. The scoring audit also verifies the historical selector and 855 development artifacts. It reads no historical transfer manifest.
5. Each checkpoint is evaluated by both Torch and NumPy deployed integer passes. Exact weights for zero, one or two disagreeing codes are 181, 99 and 121 per assignment. Across 16 assignments per cell these sum to 8,000 per source, 896,000 over 112 sources. The independent calculation uses products of 9 and 11 plus 100 for aligned outcomes. All strict violations are replayed. A threshold crossing requires magnitude above 4,480 integer units. Every scores.csv row includes the checkpoint digest. Each parent has nine new rows and five reused references (continuation, x, y, repeat and new singleton). References may overlap.
6. The analysis validates [release hashes](../results/interaction/audit.json), recomputes the contrasts and resamples paired blocks. The first audit error and correction are preserved in [the log](../results/interaction/audit-log.md). The successful audit verified 336 score references and 3,840 vector steps without a mismatch.

## Offline replay

From the repository root, with the locked environment cached, use these commands to recompute the published estimates and plot and verify the decision from raw counts. They do not train any model.

```sh
rtk proxy uv run --offline python scripts/interaction_stats.py
rtk proxy uv run --offline python scripts/interaction_plot.py
rtk proxy uv run --offline pytest -q tests/test_interaction.py
```

On the original machine the additional command below checks local artifacts, the preflight and fit script hashes, every direction archive, sampling and evaluation. It rewrites the same derived CSVs and audit manifest. Keep assertions enabled. Check for any differences from the committed files before using the regenerated statistics.

```sh
rtk proxy uv run --offline python scripts/interaction_audit.py
rtk git diff --exit-code -- results/interaction
```

The script and reservation guard remain in place for provenance. Historical checkpoints are local and excluded from Git. This is an internal computational replay, without independent external confirmation.
