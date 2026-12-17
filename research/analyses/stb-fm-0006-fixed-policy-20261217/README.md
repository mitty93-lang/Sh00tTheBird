# Fixed-policy cost thresholds for missing letter descriptors

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

This analysis uses the [exact previously released aggregate](../../artifacts/stb-fm-0006-letter-balanced-20261217/letter-balanced-results.json) on the same held records and already-fixed thresholds. A correct issue earns one, a wrong issue costs w, and abstention is zero. This is retrospective, not a new holdout, calibration, retraining, OCR or model release.

- Reserved pair: ExtraTrees had 2,438 correct and 29 wrong, versus 1,737 correct and 49 wrong for the continued head. The continued head cannot win at any nonnegative error penalty. At w = 2438/29 the matched trees tie abstaining everywhere.
- Intact and previously studied edge-count loss: the continued head ties the trees at w = 617/17 and 1289/42, respectively. Abstention also becomes competitive at high error costs. No policy or default changed.

Run `python -B compare.py ../../artifacts/stb-fm-0006-letter-balanced-20261217/letter-balanced-results.json --check` from this directory. It derives exact breakpoints, checks 6,003 direct comparisons and refuses substituted data. Source reference: David Slate, UCI Letter Recognition (CC BY 4.0). No source rows or weights included. Authored checker under original repository license.
