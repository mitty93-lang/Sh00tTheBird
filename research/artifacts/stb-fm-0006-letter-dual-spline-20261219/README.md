# STB-FM-0006: Letter Dual-Spline Confirmation
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Require unique top-class agreement between fixed and training-quantile spline models; sort accepted candidates by the mean-posterior margin. Threshold is selected on independently split development. Frozen original data and 54 prior cells are unchanged. Held correct/wrong: complete: spline_confirmation 2767/333, quantile_splines 2752/355, spline_effects 2748/332, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: spline_confirmation 623/80, quantile_splines 624/88, spline_effects 623/87, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: spline_confirmation 1634/199, quantile_splines 1618/209, spline_effects 1616/202, harmonic_confirm 1841/9, weighted_margin 1851/11. No model or weights promoted.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` with pinned David Slate UCI Letter Recognition CC BY 4.0 (https://archive.ics.uci.edu/dataset/59/letter), data unbundled. Timing is a controlled corpus-row perturbation.
