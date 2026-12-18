# STB-FM-0006: diagonal class-mixture letter comparator
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit four diagonal Gaussian components per class with fixed seed and
variance floor on the pinned 12,925 training examples. Score per-class
densities times training priors; independent 2,146 dev calibrates coverage.
Same 3,597 held and same guarded correspondence as weighted trees.
Dense jitter2 mixture 597 correct/137 wrong vs prior four K-means
531/189 and weighted 720/6. Clean 2587/539 vs 2310/797 and 3132/20.
No default or weight promotion. No records or coefficients included.
David Slate, UCI Letter Recognition CC BY 4.0; archive pin transfer.py.
Run python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
