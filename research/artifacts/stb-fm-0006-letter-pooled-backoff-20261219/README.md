# STB-FM-0006: Letter Pooled-Joint Backoff
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Preserve the fixed 32 training pseudocounts per pair; allocate half to the class-marginal product and half to a smoothed joint table pooled over training classes. Calibrate only on development. All 54 previous result cells and actual source split remain frozen. Held correct/wrong: complete: pooled_backoff_nb 2717/422, backoff_pairs_nb 2705/404, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: pooled_backoff_nb 619/99, backoff_pairs_nb 620/98, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: pooled_backoff_nb 1608/248, backoff_pairs_nb 1591/237, harmonic_confirm 1841/9, weighted_margin 1851/11. Engineering results only; no weights, defaults, or full model promoted.

Pinned UCI Letter Recognition (David Slate, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter), no data bundled. Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip`. Synthetic timing perturbations use corpus row positions.
