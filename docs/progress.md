# Progress ledger

2026-12-11 • Local checkout 94b4f9e. Read all 519 lines. Original retained and copied byte for byte. No external experiments. P0 uses uv Python 3.12, CPU. See results/p0.log for environment, split IDs and verification.

Ordered work queue (spec §§11–15 governs all gates)
1. P0 bootstrap and exact fixtures
2. P1 verification, reasons, consistency, differential suite
3. P2 offline paired campaigns and replication
4. P3 expanded interventions and D2
5. P4 typed agent operators and adversarial adapter tests
6. P5 autonomous budgets and memory
7. P6 real data and scaling
8. P7 read-only lab

P0 d697e36 • uv sync --python 3.12, uv run ruff check src tests, uv run mypy src, uv run pytest -q, uv run reasonforge fixture. Initial C408 lint fixed, 3 passed. Darwin arm64 MPS present, CUDA absent.
P1 • same lint/type/test sequence (results/p1.log). Initial B023 lint resolved by binding test closures. 8 passed including 240 exhaustive comparisons (80 networks, 80 binary trees, 80 truth functions), analytic neighbors for 64-pixel fixture, triple minimum and semantic failure on row 1792. No disagreement. V0/V1 only, independent SAT/BDD still queued. Added finite MaxSAT prototype toward I11. No portable proof objects.

## P2 • 2026-12-11

- 964efcb froze [ADR 001](decisions/001-pilot.md). Resolved mypy dictionary and NumPy signature diagnostics before fitting. Ran `uv run reasonforge run --config configs/smoke.json`. [Smoke](../results/smoke.log) used 512 draws, 3 baseline epochs. D0 learned constants at 50% independent accuracy, so R0 returned empty and no changed witnesses. D1 yielded edits even for the clean smoke model. Full-box baseline queries timed out. No smoke outcome used as a full study.
- df79542 added gradient, same-source edit, reproducibility and safe checkpoint tests. [Preflight](../results/preflight.log) passed 11 tests. Ran `uv run reasonforge run --config configs/pilot.json` with seeds 11, 23, 37, 53 and 71. [Raw stdout](../results/pilot/run.log), [report](../results/pilot/report.md), [per-seed extraction](../results/pilot/discovery.md). Baselines used 4096/8000 draws. Batches are evenly partitioned with maximum 128, so D1 used 126–127 per update and 31 replacements, a small deviation from 32/128 in ADR 001. D0 used 160 updates per repair, D1 315. Same number of updates within tasks, different forward/backward cost. I4 starts at the transplanted row and flips its mutable reason bits. I6 applies CE at the starting row plus the pair loss.
- A1/A2/A6 and C1/C2/C5 pilots. All 20 parents had finite R0 proofs. Selected transplants yielded 36 D0 planted, 55 D1 planted and 14 clean D1 edited rows. Multiple edits can share a source. Eleven parents had no validated changed transplant, including D1 planted seeds 23 and 53. No spontaneous pure planted triple established. Three D0 R1 searches exhausted their bounds. Capped D1 R2 results were incomplete. Random controls match edit count and size conditional on successful transfers. This leaves a fully independent equal-search-budget C5 comparison open.
- D1–D4 and E1/E5 pilots. 54 trained child branches, 35 refutations, 11 accepted by development criteria. Among planted D0 parents I3 lost 2.20 independent accuracy points on average. I5 gained 0.57 and passed twice. Among three eligible planted D1 parents I6 gained 5.97 points and passed twice. The one eligible clean D1 case contributed five acceptances. These are exploratory within-source-split comparisons. Unknown full-box checks remain separate. Gradient mask ablations, multiple lambda values and alternate deletion orders remain open.
- Ran `uv run python scripts/audit.py` and `uv run python scripts/replicate.py`. All 74 checkpoints reloaded. Checked split membership, witness geometry or Boolean labels, row hashes, original target status, changed parameters and metrics. [Fresh seed 11](../results/replicate.log) matched on all 16 deployments. No final evaluation. Artifacts are local under artifacts/ with their manifests. No remote push or paid calls.
- c82fd32 registered [F2](decisions/002-redundancy.md). Ran `uv run python scripts/redundancy.py`. [All five](../results/f2.log) retained paired dependence on both codes despite I3 target refutation. One of 50 audit explanations stopped overlapping both. This was one round.
- Generated the [report](../results/pilot/report.md) with `uv run python scripts/report.py`. The comparison uses a fixed split and paired seed intervals. A solved example does not warrant an autonomous policy.

## P3 entry and remaining gates

- 4252635 registered [I12](decisions/003-head.md). Ran `uv run python scripts/head.py`. [Solver log](../results/head.log) and [constraints and exact deltas](../results/head) preserve both successes and failures. Minimum class-1 head changes of 104 and 681 integer units at seeds 23 and 71 respectively broke the reason and satisfied all training anchors, but introduced 4 and 8 new failing dev sources versus I3's 2 and 7. Both rejected. Seeds 11 and 53 were infeasible within the cap. Seed 37 returned UNKNOWN during optimization. No claim of unconstrained infeasibility.
- [Final checks](../results/checks.log) use the commands in .github/workflows/cpu.yml plus scripts/audit.py. Added an independent test-only reduced ordered BDD with 200 random tables, conditioning monotonicity, CLI integration, idempotent resume, tamper detection and analytic head optimum. CI definition added locally. No external runner invoked.
- Next P3 work includes I7–I10, I11 beyond the finite prototype, I12 soft constraints, I13–I15, D2 and mask ablations. The general specification language, reusable V2–V5 backends, full schema migrations and role access controls remain incomplete. Current typed config and result records coexist with JSON dictionaries. The deterministic runner is local and trusted. Do not expose its raw datasets to agents. P4–P7 remain queued in order with the original experiment catalog and gates intact.
