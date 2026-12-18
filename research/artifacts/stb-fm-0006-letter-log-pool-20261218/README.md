# STB-FM-0006: Letter Logarithmic Opinion Pool
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

A fixed equal logarithmic pool rewards agreement between the same full-covariance class-density and weighted tree models. Fixed 0.001 additive smoothing keeps every class score defined. The cutoff is selected on independent development examples only. The exact same 12,925 training, 2,146 development, and 3,597 held rows and 54 pairing cells are preserved.

Held correct/wrong: complete: logarithmic 3091/14, equal arithmetic 3091/13, dev-Brier arithmetic 3098/26, weighted tree 3132/20; dense_dropout: logarithmic 711/4, equal arithmetic 709/4, dev-Brier arithmetic 715/6, weighted tree 720/6; mild_dropout: logarithmic 1816/9, equal arithmetic 1823/8, dev-Brier arithmetic 1825/13, weighted tree 1851/11. Scope is source and aggregate comparison only. Runtime probabilities, defaults, and model releases are unchanged.

Replay with NumPy 2.3.5 and scikit-learn 1.8.0 using `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip`. UCI Letter Recognition dataset (David Slate, CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter, is pinned and not bundled. Timing perturbations are synthetic row offsets, not real sensor clocks.
