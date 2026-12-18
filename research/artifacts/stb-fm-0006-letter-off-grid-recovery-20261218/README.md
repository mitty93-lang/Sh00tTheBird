# STB-FM-0006: off-grid capture offset recovery
Adam Joseph Rivers, Synthicsoft Labs LLC.

The last cycle's seven fixed offset choices abstain when the true offset
falls between them. Here, equal shared descriptors nominate the observed
integer differences within a declared ±100-unit window, then a unique
highest reciprocal-exact count with at least three matches is required.
Shared block tags come from the simulated 64-row capture grouping, not
original row identities. No labels, holdout parameter selection or
individual identity are used by inference.

With alternating ±17 (omitted by the fixed grid), all three dropout
conditions recovered 63/63 offsets. Dense dropout: 1,213 correctly paired
records and 1,162 correct labels on a fresh matched 48-tree classifier.
The fixed grid abstained entirely; a wide interval given the true
magnitude matched the same result in this simulation. At alternating ±113,
all calibrated conditions abstained. This is a finite synthetic capture
skew applied to original held letter descriptors, not equipment timing
or model promotion. No raw rows, model files or defaults are published.

Author David Slate, UCI Letter Recognition, CC BY 4.0. Replay:
python -B evaluate.py ORIGINAL_ZIP, using the exact pin in transfer.py and
the archive at https://archive.ics.uci.edu/static/public/59/letter+recognition.zip.
Requires NumPy 2.3.5 and scikit-learn 1.8.0. Test: python -B -m unittest -q.
