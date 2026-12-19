# STB-FM-0006: Letter Triangular Main-Effect Kernels
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Apply fixed ordinal neighbor weights 1/4, 1/2, 1/4 to additive main-effect features while preserving the existing coarse and fine pair features. Fit only on training, set acceptance cutoff only on development, maintain all 54 previously reported matched results. Held correct/wrong: complete: kernel_effects 2731/342, main_effects 2744/343, backoff_pairs_nb 2705/404, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: kernel_effects 618/84, main_effects 620/92, backoff_pairs_nb 620/98, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: kernel_effects 1615/199, main_effects 1613/195, backoff_pairs_nb 1591/237, harmonic_confirm 1841/9, weighted_margin 1851/11. No promotion or default changes.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` with pinned David Slate UCI Letter Recognition CC BY 4.0 (https://archive.ics.uci.edu/dataset/59/letter), unbundled. Perturbed timing uses corpus row offsets.
