# STB-FM-0006: shrinkage-discriminant letter comparator
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit a new linear discriminant model with pooled covariance shrinkage
0.15 on the same pinned 12,925 training IDs. Compare against a fresh
matched replay of weighted-margin ensemble on identical held guarded
pairs. The independent 2,146-row development confidence coverage sets
the discriminant cutoff at 0.08370971093558446. No held selection.

On 3,597 frozen held original UCI letters, full-view clean candidate
2,225 correct/876 wrong vs baseline 3,132/20. Dense jitter2 candidate
525/199 vs baseline 720/6. This configuration fails the promotion gate;
no weights or defaults change. No raw training examples distributed.
Clock conditions are synthetic. Replay with UCI Letter Recognition
David Slate, CC BY 4.0, exact pin transfer.py. Use NumPy 2.3.5 and
sklearn 1.8.0, python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
