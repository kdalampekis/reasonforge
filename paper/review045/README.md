# Decision 045 · Internal manuscript

[Paper](manuscript.pdf) · [Source](manuscript.md) · [Questions for eventual specialist discussion](review-brief.md)

This replaces the earlier text for internal consideration. External review is deferred pending the proposed Decision 046. No public release, submission or contact is approved. Attribution, applicable Apart Research clearance and distribution rights remain to be checked. The original paper at 0a02f78 and campaign at 9eb58d8 remain historical records.

The 147 count comes from the frozen slots. The specific witness and curve coverage are retrospective presentations of existing outputs. No classifier has been called for this edition. Run `python -I check.py` from this folder with Python 3.12. The standard-library check verifies the source decoder, membership claims for all 697 states of block 1 slot 101, aggregate loss flags and the five stored query prefixes for each of 5,120 traces. The margin column is archived model output. This checks implications of those outputs without re-executing the models.

The slots, blocks, primary, effects, frontier and coverage CSV files are unmodified copies from campaigns/045/tables. The primary rows are ordered H1 through H4. For slot counts, V1–V3 count valid flips by size and T1–T3 count valid prediction minima. Prefix valid counts use the study's clean-correct eligibility. extract.py derives witness.csv and prefixes.csv from SHA-checked local logs. The internal packet is self-contained for check.py. It omits model checkpoints and campaign-private logs.
