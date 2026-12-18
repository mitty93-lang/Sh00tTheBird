# STB-FM-0006: Proper-score calibration of density and tree probabilities
Synthicsoft Labs LLC, Adam Joseph Rivers, CEO & Founder.

The fixed 50/50 probability ensemble from the preceding experiment is compared with a blend fit only on development examples. The new method minimizes the multiclass Brier score over a convex mix, choosing density weight 0.856. Acceptance cutoffs are determined on development and reused unchanged on all held regimes. Training, development, and held-out sizes remain 12,925, 2,146, and 3,597; mask, timing perturbations, pairing, and reference trees are unchanged.

Held dense jitter 2: learned blend 715 correct/6 wrong, fixed blend 709/4, existing weighted margin 720/6. Clean: 3,098/26 vs 3,091/13 and 3,132/20. Mild jitter 2: 1,825/13 vs 1,823/8 and 1,851/11. Learning the probability blend does not dominate the alternatives. No default, model, or weight promotion.

Replay using Python, NumPy 2.3.5 and scikit-learn 1.8.0: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip`. The independently acquired UCI Letter Recognition archive (David Slate, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter) is hash checked, not bundled. Timing perturbations are constructed from source row positions, not measured hardware. Source, tests and aggregate results only.
