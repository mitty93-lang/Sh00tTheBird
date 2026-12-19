# STB-FM-0006: Letter Cumulative Ordinal Effects
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Instead of isolated marginal bins, encode each descriptor as the set of cumulative thresholds it crosses, scaled by the square root of the threshold count. Keep coarse/fine pair effects, fixed training parameters, dev-only cutoff, all 54 comparator cells and the exact original split. Held correct/wrong: complete: cumulative_effects 2703/400, kernel_effects 2731/342, main_effects 2744/343, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: cumulative_effects 614/101, kernel_effects 618/84, main_effects 620/92, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: cumulative_effects 1604/236, kernel_effects 1615/199, main_effects 1613/195, harmonic_confirm 1841/9, weighted_margin 1851/11. No promotion or defaults changed.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` with pinned UCI Letter Recognition (David Slate, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter). Raw data/weights excluded. Timing is generated from row offsets.
