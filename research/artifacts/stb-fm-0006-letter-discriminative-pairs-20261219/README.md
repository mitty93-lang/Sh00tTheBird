# STB-FM-0006: Letter Sparse Discriminative Pairs
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Fit a sparse discriminative logistic SGD model on exactly the same eight training-selected pair descriptors rather than class-conditional tables. Fixed 35 epochs, learning schedule and seed; independent development selects margin cutoff. Held correct/wrong: complete: discriminative_pairs 2499/612, conditional_pair_nb 2693/429, backoff_pairs_nb 2705/404, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: discriminative_pairs 558/143, conditional_pair_nb 614/102, backoff_pairs_nb 620/98, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: discriminative_pairs 1464/357, conditional_pair_nb 1588/249, backoff_pairs_nb 1591/237, harmonic_confirm 1841/9, weighted_margin 1851/11. All 54 comparator cells unchanged. No weights, model or defaults promoted.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` with pinned UCI Letter Recognition (David Slate, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter), no data bundled. Timing perturbations simulate row offsets.
