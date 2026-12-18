# One pooled head versus two layout specialists
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

A common head could simplify deployment, but does it save model structure without losing accuracy? This experiment fits one 48-tree ExtraTrees head on both known layouts with explicit presence indicators, using two views of each of 12,925 grouped training rows. It compares the two existing layout-specific fits on exactly the same 3,597 held rows. The doubled training views are not independent original cases.

Pooled versus separately routed correct counts were 3,184 vs 3,204 on A and 3,341 vs 3,357 on B, with original complete-input control unchanged at 3,438. The single pooled ensemble used 1,140,786 tree nodes, versus 915,944 total nodes across the two specialists. It did not beat the separate fits on these measures. No defaults, weights or model publication.

Data: David Slate, UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. Run python pooled.py UCI_ZIP with exact archive pin and dependencies listed in RESULT.json; run python -m unittest -v for independent layout encoding checks. Source and aggregates only.
