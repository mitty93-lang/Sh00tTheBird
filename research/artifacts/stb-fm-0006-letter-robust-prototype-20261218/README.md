# STB-FM-0006: robust median prototype qualification
Adam Joseph Rivers, Synthicsoft Labs LLC.

Fit class-wise medians and feature-wise IQR scales to the unchanged
12,925 original UCI letter training IDs. Convert normalized L1 distance
to scores and choose a confidence cutoff against the independent 2,146
development set. Compare with the weighted-tree baseline on the exact
same pairs from the 3,597 held set. No held selection.
Dense jitter2 prototype 414/315 versus weighted 720/6 correct/wrong;
clean 1771/1372 versus 3132/20. No promotion, raw examples or fitted weights.
David Slate, UCI Letter Recognition CC BY 4.0; original SHA transfer.py.
NumPy 2.3.5/sklearn 1.8.0; python -B evaluate.py ORIGINAL_ZIP;
python -B -m unittest -q.
