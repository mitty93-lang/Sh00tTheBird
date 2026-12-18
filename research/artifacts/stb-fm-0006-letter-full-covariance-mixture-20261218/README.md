# STB-FM-0006: full-covariance letter density comparator
Adam Joseph Rivers, Synthicsoft Labs LLC.

Change only classwise covariance family from diagonal to full while
keeping four components, the same variance floor and seed. Fit on the
unchanged 12,925 UCI Letter training IDs; separate 2,146 development
coverage calibration and 3,597 held IDs. Identical held pair selections.
Dense jitter2 full covariance 716 correct/6 wrong, diagonal 597/137,
weighted trees 720/6. Clean full 3093/33, diagonal 2587/539, weighted
3132/20. Improvement over diagonal is not enough for promotion.
No raw rows, parameters or defaults changed. Capture jitter is simulated.
David Slate UCI Letter Recognition CC BY 4.0; hash pin transfer.py.
Run python -B evaluate.py ORIGINAL_ZIP and python -B -m unittest -q.
