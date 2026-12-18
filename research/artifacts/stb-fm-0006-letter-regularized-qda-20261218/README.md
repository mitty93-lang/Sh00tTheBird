# STB-FM-0006: regularized quadratic discriminant
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit a QDA with fixed regularization 0.2 on 12,925 pinned UCI Letter
training rows. Calibrate confidence-gap coverage only on 2,146 disjoint
development rows; unchanged 3,597 held rows and identical guarded pairs.
Held clean QDA 1,764 correct/1,392 incorrect versus pooled-covariance LDA
2,225/876 and weighted trees 3,132/20. Dense jitter2 QDA 406/327 versus LDA
525/199 and weighted trees 720/6. No promotion, defaults, weights or raw rows.
Synthetic clock perturbation is not field sensor evidence.

David Slate, UCI Letter Recognition CC BY 4.0; archive pin transfer.py.
Python NumPy 2.3.5/sklearn 1.8.0: python -B evaluate.py ORIGINAL_ZIP;
python -B -m unittest -q.
