# STB-FM-0006: Letter Reciprocal-Rank Fusion
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

This comparison replaces probability-scale pooling with equal reciprocal-rank scores. Each model contributes the reciprocal of the average rank within ties; the held scoring applies the cutoff frozen on development. Discrete rank margins can tie, so matched development capacity is a target, not an exact held quota. Original tree/density fits, 12,925/2,146/3,597 corpus split and all 54 pairing cells are unchanged.

Held correct/wrong: complete: rank_pool 3327/56, log_pool 3091/14, density_tree_pool 3091/13, weighted_margin 3132/20; dense_dropout: rank_pool 766/17, log_pool 711/4, density_tree_pool 709/4, weighted_margin 720/6; mild_dropout: rank_pool 1954/35, log_pool 1816/9, density_tree_pool 1823/8, weighted_margin 1851/11. No runtime default, weights, or full model released.

Use `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` under NumPy 2.3.5, SciPy and scikit-learn 1.8.0. UCI Letter Recognition (David Slate, CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter, is pinned and not bundled. Row-position perturbations simulate timing; no hardware data are included.
