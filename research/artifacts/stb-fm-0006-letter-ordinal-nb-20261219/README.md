# STB-FM-0006: Letter Ordinal Descriptor Tables
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Fit a fixed Laplace-smoothed independent categorical descriptor model on the actual ordinal features (16 predeclared bins). Candidate acceptance margin comes only from independent development. All prior 54 cells reproduce exactly. Held correct/wrong: complete: ordinal_nb 2414/700, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: ordinal_nb 552/156, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: ordinal_nb 1424/418, harmonic_confirm 1841/9, weighted_margin 1851/11. Engineering evidence only, no weights or defaults changed.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip`, under NumPy 2.3.5 and scikit-learn 1.8.0. Data: David Slate, UCI Letter Recognition CC BY 4.0 (https://archive.ics.uci.edu/dataset/59/letter), pinned and not bundled. Imagined timing perturbations use corpus row positions.
