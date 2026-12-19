# STB-FM-0006: Exact Descriptor Pair Matching
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Exact disjoint matching maximizes summed quantized training joint-bin label information, replacing the prior greedy pairing. Pairs [[0, 13], [1, 4], [2, 3], [5, 9], [6, 15], [7, 8], [10, 11], [12, 14]]. The complete fitted class tables use the same smoothing, dev-only cutoff and frozen comparisons. Held correct/wrong: complete: optimal_pairs_nb 2653/540, trained_pairs_nb 2587/525, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: optimal_pairs_nb 594/121, trained_pairs_nb 593/119, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: optimal_pairs_nb 1557/323, trained_pairs_nb 1510/307, harmonic_confirm 1841/9, weighted_margin 1851/11. No models, weights or defaults promoted.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` on David Slate UCI Letter Recognition CC BY 4.0 (https://archive.ics.uci.edu/dataset/59/letter). Original corpus is pinned and not bundled. Timing is a deterministic simulation.
