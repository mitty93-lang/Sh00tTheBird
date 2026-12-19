# STB-FM-0006: robust specialist mixture

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

This offline letter checkpoint tests a fixed convex mixture of the repeated-clean and signed-trained view-A specialists. An eleven-point development-only grid minimizes worst log loss at three signed shifts, subject to a clean-development loss tolerance of 0.01. Chosen signed-trained weight is 0.9; each system has an independent clean-development margin cutoff aiming at 85% acceptance inclusive of ties. No held outcome selects weights or cutoffs.

On the same 3,597 held identities at -2/+2, accepted correct counts improve 2,306→2,521 and 2,343→2,529, with wrong 207→196 and 201→168. On clean rows, accepted wrong rises 120→151 and correct drops 2,903→2,871. This is a bounded drift-robustness tradeoff and does not support promotion. All prior exact evidence remains unchanged, and no defaults or weights were changed.

Replay Python, NumPy 2.3.5, scikit-learn 1.8.0 and David Slate's UCI Letter Recognition (CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter. `python -B -m unittest -q`; `python -B evaluate.py path/to/uci.zip`. Original replay code and aggregate summaries only.
