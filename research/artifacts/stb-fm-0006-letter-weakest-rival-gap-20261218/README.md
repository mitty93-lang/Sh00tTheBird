# STB-FM-0006: weakest-view rival gap qualification
Adam Joseph Rivers, Synthicsoft Labs LLC.

For the same weighted merged winner and runner-up, use the weakest
constituent model's score difference between those classes. Fixed
predictions and model configurations; only the confidence ranking
changes. Independent clean development matched coverage selects cutoff
one count (inclusive). No use of held labels to choose the cutoff.

Frozen 3,597 held original UCI glyphs: complete clean raw margin produced
3,132 correct/20 wrong versus weakest rival gap 3,128/41; dense jitter2
720/6 versus 712/10; mild jitter2 1,851/11 versus 1,838/23. This does not
qualify as a replacement. The tested clock perturbations are simulated.
Exact training 12,925 IDs and independent development 2,146, no raw rows
or fitted model weights included. Defaults unchanged.

David Slate, UCI Letter Recognition, CC BY 4.0, original ZIP fingerprint
in transfer.py. Replay with NumPy 2.3.5 and scikit-learn 1.8.0:
python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
