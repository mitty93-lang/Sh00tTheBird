# STB-FM-0006: full-row forest versus bootstrap forest
Adam Joseph Rivers, Synthicsoft Labs LLC.

A separate 48-tree RandomForest disables bootstrap so all training rows
reach each tree; split-feature sampling and other design constants remain
the same as the bootstrap comparator. Each top-two cutoff is selected
to match development-only unanimous coverage; full-row cutoff is 13/48.
Both receive identical guarded proposals and unchanged held labels.

Complete clean full-row 3,138 correct and 25 wrong versus bootstrap
3,126 and 30. Dense jitter2 full-row 718/9 versus bootstrap 731/9.
Mild jitter2 full-row 1,845/14 versus bootstrap 1,844/15.
This coverage/error tradeoff does not qualify a default switch.
Frozen 12,925 fit / 2,146 dev / 3,597 held; synthetic clock conditions
applied to original letter descriptors. No exported weights/raw rows.

David Slate, UCI Letter Recognition CC BY 4.0, source pin in transfer.py.
Python NumPy 2.3.5/sklearn 1.8.0. Replay python -B evaluate.py ORIGINAL_ZIP;
unit checks python -B -m unittest -q.
