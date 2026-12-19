# STB-FM-0006: Letter Training-Only Descriptor Smoothing
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

A fixed one-bin diffusion moves half each empirical training pair count to four orthogonal neighbors (clamped at the grid boundary), retaining total class mass and the same pair selection. No development or held examples enter training; threshold fit on held-out development only. All 54 historical matched cells exact. Held correct/wrong: complete: smooth_pairs_nb 2621/518, optimal_pairs_nb 2653/540, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: smooth_pairs_nb 596/122, optimal_pairs_nb 594/121, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: smooth_pairs_nb 1538/311, optimal_pairs_nb 1557/323, harmonic_confirm 1841/9, weighted_margin 1851/11. No model, weights or defaults promoted.

Pinned UCI Letter Recognition (David Slate CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter) not bundled. Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip`. Synthetic perturbations model corpus row offsets, not sensors.
