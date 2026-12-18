# STB-FM-0006: independent stacked class inference on letter views
Adam Joseph Rivers, Synthicsoft Labs LLC.

Train the three base ExtraTrees models on the unchanged 12,925 training
IDs. Deterministically subdivide the previously independent 2,146 dev
IDs, fit a regularized multinomial logistic stack on 1,420 and calibrate
its acceptance coverage on the separate 726. Inputs are the merged and
two masked-view vote vectors. Coverage target 638 from clean unanimous
predictions on the cutoff fold. No held involvement in fit or selection.

Frozen 3,597 held, complete clean weighted margin 3,132 correct/20 wrong
versus logistic stack 3,072/24. Dense jitter2 720/6 versus 708/6;
mild jitter2 1,851/11 versus 1,803/16. No broad benefit and no promotion.
Recording thresholds and predictions are experimental, simulated clock
conditions only. No raw source rows, fitted weights or default changes.

Original UCI Letter Recognition: David Slate, CC BY 4.0; original archive
fingerprint in transfer.py. Python NumPy 2.3.5 and scikit-learn 1.8.0:
python -B evaluate.py ORIGINAL_ZIP; tests python -B -m unittest -q.
