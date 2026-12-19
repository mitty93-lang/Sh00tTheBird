# STB-FM-0006: Letter Piecewise-Linear Main Effects
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Fit local linear hat features at ordinal descriptor knots 0, 3, 6, 9, 12 and 15. The main effects interpolate across larger neighborhoods while fine and coarse pairing and all training settings remain identical. Calibrate on independent development only; all 54 prior comparator cells unchanged. Held correct/wrong: complete: spline_effects 2748/332, cumulative_effects 2703/400, kernel_effects 2731/342, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: spline_effects 623/87, cumulative_effects 614/101, kernel_effects 618/84, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: spline_effects 1616/202, cumulative_effects 1604/236, kernel_effects 1615/199, harmonic_confirm 1841/9, weighted_margin 1851/11. No models or defaults promoted.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` with pinned UCI Letter Recognition (David Slate, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter). No weights or original samples bundled. Perturbations simulate timing via corpus row positions.
