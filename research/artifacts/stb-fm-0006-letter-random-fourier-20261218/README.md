# STB-FM-0006: fixed random Fourier features on letter recognition
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit a new 128-feature fixed-seed RBF approximation and logistic classifier
on the pinned 12,925 training rows. The 2,146 disjoint development rows set
a top-two confidence cutoff for matched coverage; identical 3,597 held IDs
and guarded correspondence selections as the weighted tree baseline.
Held clean candidate 2852/308 correct/wrong, weighted 3132/20; dense jitter2
654/69 versus 720/6. Not promoted. Raw rows, fitted weights and defaults
are unchanged. Clock jitter is simulated.
UCI Letter Recognition by David Slate CC BY 4.0, source pin transfer.py.
NumPy 2.3.5 and scikit-learn 1.8.0, python -B evaluate.py ORIGINAL_ZIP;
python -B -m unittest -q.
