# STB-FM-0006: Letter Multiresolution Discriminative Pairs
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

The fixed sparse logistic comparison learns a coarse four-by-four effect for every selected pair in addition to the original fine 16-by-16 effect, allowing generalization within coarse regions. Same fitted training pair order, SGD parameters, separate development cutoff and all 54 unchanged matched cells. Held correct/wrong: complete: hierarchical_pairs 2628/434, discriminative_pairs 2499/612, backoff_pairs_nb 2705/404, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: hierarchical_pairs 594/105, discriminative_pairs 558/143, backoff_pairs_nb 620/98, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: hierarchical_pairs 1560/255, discriminative_pairs 1464/357, backoff_pairs_nb 1591/237, harmonic_confirm 1841/9, weighted_margin 1851/11. No models or defaults promoted.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` from pinned David Slate UCI Letter Recognition (CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter, dataset and weights not bundled. Timing shifts use simulated corpus offsets.
