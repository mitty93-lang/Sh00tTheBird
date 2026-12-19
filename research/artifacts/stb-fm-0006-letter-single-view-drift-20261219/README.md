# STB-FM-0006: single-view descriptor drift

Adam Joseph Rivers, CEO & Founder, Synthicsoft Labs LLC.

This engineering checkpoint evaluates eighteen preregistered stress cells on the same held-out UCI Letter Recognition corpus (view A or B independently × three fixed descriptor schedules × three dropout regimes). It keeps the paired identities and the opposite source descriptors intact while recomputing affected specialist and reconstructed evidence. Compare with the incumbent harmonic classifier within each cell. The stress conditions are simulated and overlap in record identity; do not sum them as independent records.

Sparse-down in view A reopened 16 correct and 2 incorrect predictions with complete inputs, 6/1 with dense dropout, and 8/1 with mild dropout. View B alone reopened 14/0, 4/0, and 9/0. This localizes the earlier two-view failure to view A under this experimental schedule, not to pairing errors. No deployed default or weights changed.

Replay with Python, NumPy 2.3.5, scikit-learn 1.8.0, and the UCI Letter Recognition archive from https://archive.ics.uci.edu/dataset/59/letter (David Slate, CC BY 4.0). Run `python -B -m unittest -q` and `python -B evaluate.py path/to/uci.zip`. The original corpus and model weights are not distributed.
