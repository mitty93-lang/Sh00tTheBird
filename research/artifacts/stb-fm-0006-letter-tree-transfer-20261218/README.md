# Matched tree training and structured letter descriptor loss
Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Two fresh, matched 48-tree classifiers were fitted offline on 12,925 grouped training rows from the exact pinned UCI archive. The first saw complete features; the other saw one of three fixed four-feature masks on three quarters of its rows rather than increasing data volume. The 2,146 development rows were unused. Neither fit saw the reserved 11–14 mask or the 3,597 held rows. These are fresh model experiments, not replays of the previous private neural heads.

Clean-trained versus structured-mask-trained: 3,438 vs 3,291 correct on complete held rows, and 1,054 vs 834 on the reserved missing-feature block. This augmentation configuration did not improve transfer or clean accuracy. No selection on held outcomes, model/default promotion, weights or data redistribution.

Data: David Slate, UCI Letter Recognition, CC BY 4.0, https://archive.ics.uci.edu/dataset/59/letter. Reproduce with Python, NumPy and scikit-learn: python transfer.py UCI_ZIP. Exact archive pin in RESULT.json. Run python -m unittest -v for split and input-mask checks.
