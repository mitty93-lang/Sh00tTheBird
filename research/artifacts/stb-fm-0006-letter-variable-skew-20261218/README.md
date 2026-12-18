# STB-FM-0006: variable capture skew and pairing abstention
Adam Joseph Rivers, Synthicsoft Labs LLC.

This cycle asks whether a clear match remains the same when the admissible
capture interval expands. The guard admits a pair only if the exact same
reciprocal-unique pair exists at both eight and twenty-four row units. The
fixed experimental clock changes sign every 64 original source rows with
absolute shifts of 8, 24, or 96. Capture time is simulated by row index,
not a measurement of clocks or equipment. Pairing does not use labels or
original identity; original IDs are the scoring reference.

The distinct stress comparison uses the same exact pinned UCI Letter
Recognition corpus (David Slate, CC BY 4.0) and frozen 12,925 fit / 2,146
development / 3,597 held rows. A fresh 48-tree classifier is fit only on the
training portion, with no selection on held labels. Dense loss at alternating
8-unit skew: 1,213 accepted by the guard, zero detected mispairs, 1,162
correct class predictions. At 24-unit skew: the guard abstained on all
rows, while an unrestricted 24-unit interval accepted 1,212 with one
mispair. At 96-unit skew the 96-unit interval accepted 1,211 with one
mispair and the guard again returned no accepted rows. This is a measured
coverage/error tradeoff, not a guarantee against untested timing or
descriptor collisions.

Replay with Python, NumPy 2.3.5, scikit-learn 1.8.0 and the original
https://archive.ics.uci.edu/static/public/59/letter+recognition.zip:
`python -B evaluate.py ORIGINAL_ZIP`. Check `python -B -m unittest -q`.
Aggregate evidence and source only; no weights or default promotion.
