# STB-FM-0006: normalize the top-two letter vote margin
Adam Joseph Rivers, Synthicsoft Labs LLC.

Retain the exact weighted predictions, but divide the top-two gap by
combined top-two vote mass. Compare raw gap and normalized confidence
at development-only matched target coverage. Independently calibrated
cutoff 41/97 on 2,146 development rows. Identical training 12,925 and
reserved held 3,597 original UCI Letter rows before any scenario scoring.

Complete zero-jitter: normalized 3,118 correct/23 wrong versus raw
margin 3,132/20. Dense jitter2: normalized 714/4 versus raw 720/6.
Dense jitter5: normalized 162/2 versus raw 163/0. A limited reduction in
one stress slice does not support a change; no default or fitted weights
promotion. Original rows not bundled. Capture jitter remains synthetic.

Data David Slate, UCI Letter Recognition, CC BY 4.0, original ZIP pin in
transfer.py. Run python -B evaluate.py ORIGINAL_ZIP with NumPy 2.3.5 and
scikit-learn 1.8.0; exact logic tests python -B -m unittest -q.
