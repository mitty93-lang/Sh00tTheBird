# STB-FM-0006: capped histogram boosting comparison
Adam Joseph Rivers, Synthicsoft Labs LLC.

Compare a separately fit histogram gradient boosting model, fixed at
16 iterations and up to 15 leaves per class tree, against the prior
weighted cross-view margin on identical guarded held pair proposals.
No early stopping and no choice using held labels. The booster accepts
at gap 0.3489226733280425 from separately matching development coverage.
Original pinned UCI Letter fit 12,925, dev 2,146, held 3,597.

Dense jitter2 booster 695 correct/29 wrong versus weighted margin 720/6;
complete clean 3,001/124 versus 3,132/20; mild jitter2 1,770/61
versus 1,851/11. This specifically rejects this capped configuration,
not histogram boosting generally. No model promotion, raw inputs or
fitted weights. Synthetic clock shift uses real letter descriptor rows.

David Slate, UCI Letter Recognition CC BY 4.0, exact archive pin transfer.py.
Python NumPy 2.3.5/scikit-learn 1.8.0; run python -B evaluate.py ZIP and
python -B -m unittest -q for tests.
