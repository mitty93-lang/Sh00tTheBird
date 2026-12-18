# STB-FM-0006: Letter Cross-Model Confirmation
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

This quality gate accepts only when weighted tree and full-covariance density predictions agree on the same unique top class. Its confidence is the weaker model top-two gap; the cutoff is frozen using independent development rows only. Preserves the actual UCI corpus split (12,925 training, 2,146 development and 3,597 held) and all 54 original held regime/join cells.

Held correct/wrong: complete: cross_confirm 3120/16, rank_pool 3327/56, log_pool 3091/14, weighted_margin 3132/20; dense_dropout: cross_confirm 719/3, rank_pool 766/17, log_pool 711/4, weighted_margin 720/6; mild_dropout: cross_confirm 1839/10, rank_pool 1954/35, log_pool 1816/9, weighted_margin 1851/11. Source and aggregate research evidence only. Weights and defaults unchanged.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0 using `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip`. UCI Letter Recognition (David Slate, CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter, is pinned and not included. Timing perturbations simulate row positions.
