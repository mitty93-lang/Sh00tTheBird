# STB-FM-0006: Geometric Cross-Confirmation
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Tests product-of-gaps confidence with square-root scaling for uniquely concordant tree and density labels. Using a geometric rather than harmonic mean reduces the penalty of unequal positive gaps, while preserving abstention on incompatible labels. Threshold frozen independently on development. All 54 prior cells and 12,925/2,146/3,597 split unchanged. Held correct/wrong: complete: geometric_confirm 3109/14, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: geometric_confirm 717/3, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: geometric_confirm 1832/9, harmonic_confirm 1841/9, weighted_margin 1851/11. No model, weights or defaults promoted.

Replay with pinned UCI archive (David Slate, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter), not bundled: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` under NumPy 2.3.5 and scikit-learn 1.8.0. Timing perturbations are based on row positions, not physical sensors.
