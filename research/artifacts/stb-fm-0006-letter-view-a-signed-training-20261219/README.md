# STB-FM-0006: view-A signed descriptor training

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

This offline engineering checkpoint compares newly trained 48-tree specialists for the restricted view-A letter descriptors. Both receive 38,775 training rows from the same 12,925 original records. The control repeats clean rows; the candidate receives versions with signed sparse descriptor dose -1, zero and +1. Gate margins target approximately 85% acceptance on the 2,146 clean development rows, including ties. The 3,597 held identities remain frozen.

At dose -2, signed training increases total correct labels 2,874→2,951 and accepted correct 2,306→2,538, with accepted wrong 207→209. At +2 it improves accepted correct 2,343→2,555 while reducing accepted wrong 201→182. On clean data accepted correct drops 2,903→2,865 and wrong rises 120→163. The tradeoff does not qualify for promotion. No existing ensemble defaults, thresholds or weights changed. Stress cells share held identities.

Replay with Python, NumPy 2.3.5, scikit-learn 1.8.0, and original David Slate UCI Letter Recognition https://archive.ics.uci.edu/dataset/59/letter (CC BY 4.0). Run `python -B -m unittest -q` and `python -B evaluate.py path/to/uci.zip`. Original source and aggregate results only.
