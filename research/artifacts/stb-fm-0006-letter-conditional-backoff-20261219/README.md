# STB-FM-0006: Letter Conditional Richness Backoff
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Use a training-only conditional table that adds a classwise marginal pseudocount budget equal to the number of observed outcomes under each condition, with a minimum of one. Average both conditional directions. Calibration on independent development; 54 prior held cells repeat unchanged. Held correct/wrong: complete: conditional_pair_nb 2693/429, pooled_backoff_nb 2717/422, backoff_pairs_nb 2705/404, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: conditional_pair_nb 614/102, pooled_backoff_nb 619/99, backoff_pairs_nb 620/98, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: conditional_pair_nb 1588/249, pooled_backoff_nb 1608/248, backoff_pairs_nb 1591/237, harmonic_confirm 1841/9, weighted_margin 1851/11. No weights, default or model promoted.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` with pinned UCI Letter Recognition (David Slate, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter), not bundled. Timing perturbations simulate row offsets.
