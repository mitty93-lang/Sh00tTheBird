# STB-FM-0006: Letter Training-Only Descriptor Pairing
Synthicsoft Labs LLC; Adam Joseph Rivers, CEO & Founder.

Greedy disjoint feature pairing ranks descriptor pairs by mutual information of their joint bin with class on training data only. Eight selected pairs [[12, 14], [10, 11], [7, 8], [6, 9], [13, 15], [4, 5], [2, 3], [0, 1]] replace fixed adjacent pairing; smoothed model and dev-only confidence calibration retain all frozen inputs and 54 previous cells. Held correct/wrong: complete: trained_pairs_nb 2587/525, paired_nb 2546/578, harmonic_confirm 3122/14, weighted_margin 3132/20; dense_dropout: trained_pairs_nb 593/119, paired_nb 587/141, harmonic_confirm 720/3, weighted_margin 720/6; mild_dropout: trained_pairs_nb 1510/307, paired_nb 1494/348, harmonic_confirm 1841/9, weighted_margin 1851/11. No weights/default or model promoted.

Pinned UCI Letter Recognition (David Slate, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter), not bundled. Replay `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py /path/to/uci.zip` with NumPy 2.3.5/scikit-learn 1.8.0. Timing offsets use corpus row positions.
