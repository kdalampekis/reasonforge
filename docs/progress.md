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
