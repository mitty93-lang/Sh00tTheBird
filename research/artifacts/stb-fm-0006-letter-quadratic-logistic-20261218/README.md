# STB-FM-0006: second-order fitted letter model
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit a new centered/scaled degree-two interaction transform and logistic
class model on the same 12,925 original numeric fit IDs, retaining the
frozen linear discriminant and weighted-tree references. Use the separate
2,146 development IDs to set coverage by runner-up gap (0.3227453810156917).
Identical 3,597 held from the original source and guarded proposal pipeline.

Complete clean quadratic model 3,006 correct/113 wrong, discriminant
2,225/876, weighted margin 3,132/20. Dense jitter2 quadratic 702/26,
discriminant 525/199 and weighted margin 720/6. Degree-two interactions
help over the prior linear classifier but do not qualify overall.
No default or fitted weights promoted or raw training examples published.
UCI Letter Recognition David Slate CC BY 4.0, source ZIP pin transfer.py.
Use NumPy 2.3.5 and sklearn 1.8.0: python -B evaluate.py ZIP;
python -B -m unittest -q.
