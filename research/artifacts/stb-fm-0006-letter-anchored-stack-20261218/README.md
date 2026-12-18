# STB-FM-0006: anchored stacked letter probabilities
Adam Joseph Rivers, Synthicsoft Labs LLC.

Preserve the independent 1,420-ID stack training and 726-ID threshold
calibration from the prior cycle, and compare a fixed mixed distribution
(75% weighted trees and 25% logistic stack) with its competitors. Choose
confidence cutoff in the separate calibration subset for matched target
coverage; ratio declared before held inference. Models themselves use
12,925 original fit IDs; final held set remains 3,597.

Dense jitter2 fixed mixture 709 correct/6 wrong, standalone stack
708/6, weighted margin 720/6. Complete no jitter mixture 3,075/26,
standalone 3,072/24, weighted margin 3,132/20. Mild jitter2 mixture
1,806/17 versus weighted 1,851/11. No research promotion or operating
default changed. Synthetic capture disturbances, real letter data.
David Slate UCI Letter Recognition (CC BY 4.0), exact archive pin in
transfer.py. Use NumPy 2.3.5 and scikit-learn 1.8.0:
python -B evaluate.py ORIGINAL_ZIP; python -B -m unittest -q.
