# STB-FM-0006: Letter Adjacent-Pair Descriptor Tables
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

We predeclare the eight adjacent descriptor pairs and fit one 256-cell categorical table per class and pair using Laplace smoothing. This captures joint dependence within pairs, against the original independent-descriptor tables. Calibration runs on independent development only; the actual 12,925/2,146/3,597 split and all 54 comparator cells are frozen. Held correct/wrong: complete: paired_nb 2546/578, ordinal_nb 2414/700, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: paired_nb 587/141, ordinal_nb 552/156, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: paired_nb 1494/348, ordinal_nb 1424/418, harmonic_confirm 1841/9, weighted_margin 1851/11. No model or default promoted.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` using pinned UCI Letter Recognition (David Slate, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter) and NumPy 2.3.5/scikit-learn 1.8.0. Data and weights not bundled. Timing offsets simulate corpus row positions.
