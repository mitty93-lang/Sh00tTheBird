# STB-FM-0006: Letter Ordinal Main-Effect Residuals
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Add a shared per-descriptor 16-bin main effect alongside coarse and fine pair effects in the fixed sparse logistic training workflow. This isolates whether marginal trends can help the interaction model generalize. All 54 matched prior cells, original split and development-only threshold selection stay frozen. Held correct/wrong: complete: main_effects 2744/343, hierarchical_pairs 2628/434, backoff_pairs_nb 2705/404, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: main_effects 620/92, hierarchical_pairs 594/105, backoff_pairs_nb 620/98, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: main_effects 1613/195, hierarchical_pairs 1560/255, backoff_pairs_nb 1591/237, harmonic_confirm 1841/9, weighted_margin 1851/11. No model, default or weights promoted.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` with pinned David Slate UCI Letter Recognition CC BY 4.0 (https://archive.ics.uci.edu/dataset/59/letter). Source data and weights excluded; timing perturbations simulate row offsets.
