# STB-FM-0006: development-weighted letter vote fusion
Adam Joseph Rivers, Synthicsoft Labs LLC.

Choose only on the frozen 2,146 development IDs among ten fixed integer
weight triples totaling six. Compare exact squared class-probability
deviation; select 3:1:2 for merged/A/B, dev squared numerator loss
25,135,858 vs equal-weight 26,320,440 with common denominator. Confidence
calibrated on development to the same target coverage as clean
unanimity, with boundary ties kept, cutoff 120/288. Models continue to
train on the 12,925 exact non-overlapping training IDs.

On frozen 3,597 held rows, dense jitter2 guarded pairs yielded weighted
718 correct/10 wrong vs equal 712/10. Complete clean 3,100/32 vs
3,087/30; mild jitter2 1,826/20 vs 1,817/19. Better development score did
not dominate held errors. No threshold fit on held, weights/default
promotion, runtime hardware claims or raw source data included.

Data David Slate, UCI Letter Recognition CC BY 4.0; source pin transfer.py.
Replay with NumPy 2.3.5 and scikit-learn 1.8.0:
python -B evaluate.py ORIGINAL_ZIP; python -B -m unittest -q.
