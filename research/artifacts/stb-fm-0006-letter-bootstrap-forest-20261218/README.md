# STB-FM-0006: matched-budget bootstrap forest comparator
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit a separate 48-tree bootstrap RandomForest on the same 12,925 original
fit IDs and merged features used by the prior model. Select its top-two
probability gap cutoff on only 2,146 independent development IDs to match
unanimous acceptance coverage. Frozen 3,597 held rows are untouched prior
to outcome scoring; all models receive identical guarded pair proposals.
The fitted cutoff is 10/48.

Complete no jitter: forest 3,126 correct/30 wrong versus weighted margin
3,132/20. Dense jitter2: forest 731/9 versus 720/6, a real coverage/error
tradeoff. Mild jitter2: forest 1,844/15 versus 1,851/11. No default promotion
or fitted weights. Simulation clock offsets, actual original letter data.
David Slate UCI Letter Recognition CC BY 4.0; source pin in transfer.py.
Run python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q
with NumPy 2.3.5 and scikit-learn 1.8.0.
