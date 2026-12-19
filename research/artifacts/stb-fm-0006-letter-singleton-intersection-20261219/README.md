# STB-FM-0006: Letter Singleton Set Intersection
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Fit each model score floor from its true-class scores on independent development only, at the fixed bottom-decile index. Intersect both eligible label sets and return a prediction only for a singleton. This is a score-floor experiment rather than a coverage guarantee. All prior 54 held cells and actual corpus split remain unchanged. Held correct/wrong: complete: singleton_intersection 3019/16, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: singleton_intersection 688/4, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: singleton_intersection 1773/12, harmonic_confirm 1841/9, weighted_margin 1851/11. No model, defaults or weights promoted.

Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` using pinned David Slate UCI Letter Recognition (CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter), not bundled. Timing perturbations model simulated row offsets.
