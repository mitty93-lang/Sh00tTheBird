# STB-FM-0006: Per-Label Singleton Floors
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Fit lower-decile score floors per true label and per model on independent development; a class with fewer than 20 observations uses the already frozen global floor. Return only a single class in the intersection, otherwise abstain. Benchmark confirms unchanged frozen prior results for 54 cells. Held correct/wrong: complete: label_intersection 3021/22, singleton_intersection 3019/16, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: label_intersection 689/8, singleton_intersection 688/4, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: label_intersection 1773/17, singleton_intersection 1773/12, harmonic_confirm 1841/9, weighted_margin 1851/11. Engineering evidence only; no weights or defaults changed.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` with pinned UCI Letter Recognition (David Slate, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter). Raw corpus and weights are not bundled. Timing offsets simulate row positions.
