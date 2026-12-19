# STB-FM-0006: two-view routing transfer

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

Offline OCR engineering checkpoint. Test the frozen view-A predicted-class routing alongside a 48-tree view-B specialist, trained only on the original train split. Clean view B and view A are pooled equally. The comparison uses the same fixed clean-development cutoff and known paired identities. The three rosters include all 3,597 held identities and two predeclared overlapping dropout subsets; this tests paired-classification transfer, not whether an unconstrained matcher can recover pairs. Only the view-A descriptors are subjected to fixed signed stress.

At full roster, strongest negative/positive stress improves accepted correct/wrong 2,805/24→2,819/23 and 2,826/18→2,838/18. Clean instead goes 3,014/19→3,009/21. The earlier isolated A improvement therefore does not automatically carry over to clean decision fusion, and no model/weights/default were promoted. Prior metrics match exactly. Original source and aggregate results only.

Replay with Python, NumPy 2.3.5, scikit-learn 1.8.0 and original David Slate UCI Letter Recognition (CC BY 4.0), https://archive.ics.uci.edu/dataset/59/letter. Run `python -B -m unittest -q` and `python -B evaluate.py path/to/uci.zip`.
