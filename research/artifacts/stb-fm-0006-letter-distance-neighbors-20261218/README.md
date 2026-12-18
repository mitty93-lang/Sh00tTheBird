# STB-FM-0006: seven-neighbor held letter comparator
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit an exact seven-neighbor Euclidean classifier with inverse-distance
votes using the same 12,925 training IDs and normalized letter features.
Development-only matched coverage chooses the top-two gap cutoff
0.40850971629269545 on 2,146 disjoint records. Once frozen, candidate and
weighted margin score the same guarded proposals on 3,597 original held
records. No held selection or fitted models packaged.

Clean full views: neighbor 3,075 correct/37 wrong vs weighted margin
3,132/20. Dense jitter2: 700/11 vs 720/6. Mild jitter2: 1,819/24 vs
1,851/11. No promotion. Actual held letter measurements use simulated
capture drift. David Slate, UCI Letter Recognition CC BY 4.0; original
ZIP pin in transfer.py. Python NumPy 2.3.5/scikit-learn 1.8.0:
python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
