# STB-FM-0006: Letter Training-Quantile Splines
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Place piecewise-linear marginal knots using fixed training quantiles per descriptor, deduplicate ties and preserve full 0–15 endpoints. Coarse/fine pair effects and all 54 matched controls are preserved. Threshold uses independently split development only. Held correct/wrong: complete: quantile_splines 2752/355, spline_effects 2748/332, kernel_effects 2731/342, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: quantile_splines 624/88, spline_effects 623/87, kernel_effects 618/84, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: quantile_splines 1618/209, spline_effects 1616/202, kernel_effects 1615/199, harmonic_confirm 1841/9, weighted_margin 1851/11. No promotion or default changed.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` with UCI Letter Recognition (David Slate, CC BY 4.0; https://archive.ics.uci.edu/dataset/59/letter) pinned and not bundled. Timing uses simulated row offsets.
