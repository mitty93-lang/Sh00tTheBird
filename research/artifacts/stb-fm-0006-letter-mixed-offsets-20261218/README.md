# STB-FM-0006: two capture offsets within one letter block
Adam Joseph Rivers, Synthicsoft Labs LLC.

This checkpoint tests a different failure mode from one-offset recovery:
capture timing can switch halfway through a shared block. Equal descriptor
keys propose shifts within ±100 original-row units; the experimental model
retains at most two independently supported shifts. A tie at the second
boundary abstains rather than breaking ties by identity. Edges ambiguous
across both retained shifts are discarded.

Original UCI Letter Recognition, David Slate CC BY 4.0, exact frozen split
12,925 training / 2,146 development / 3,597 held. With dense dropout and
within-block shifts +17/-24, one-offset pairing accepted 413 (399 correct
classifications). Dual-offset pairing accepted 1,213 (1,162 correct), zero
mispairs both. The +17/-96 comparison also yielded 413 vs 1,213. At +17/-113
both recovered only 600 in-bound pairs. The single +17 control stayed at
1,213 for both. No held labels informed parameter selection. Source row
indexes model time for this experiment; shared block IDs do not identify
individual glyphs. No measured hardware claim or full-model promotion.

Use NumPy 2.3.5 and scikit-learn 1.8.0, `python -B evaluate.py ORIGINAL_ZIP`
with https://archive.ics.uci.edu/static/public/59/letter+recognition.zip
whose hash is in transfer.py. Test with `python -B -m unittest -q`.
